"""一次扫描建立偏移索引，音频码保留在原 JSONL。"""
import json
import random
import sqlite3
from collections import Counter
from array import array
from pathlib import Path
from soulx_swift.data import encode_sequence, row_sequence
from .events import KINDS, extract


def encode(row, layout, max_length=640):
    """复用 Swift 的 woASR 编码，返回原生输入 ID 和每块的 0～4 类别。当前训练只接受稠密样本。"""
    data = encode_sequence(row_sequence(row), layout, strip_asr=True,
                           block_loss_mask=row.get("block_loss_mask"))
    y = data["labels"][4::3]
    if -100 in y or len(y) != row.get("block_count", len(y)) or len(data["input_ids"]) > max_length:
        raise ValueError(f"expected dense aligned clip <= {max_length} tokens: {row.get('id')}")
    return data["input_ids"], y


def metadata(row):
    """仅保留场景、标注和时间字段，避免把完整音频和文本复制到索引中。"""
    return {key:row[key] for key in ("audio_sha256","screening","decision_ms","duration_ms",
                                     "rl_events","label_sources","language") if key in row}


class Dataset:
    """按事件而非整条录音抽样，同一条剪辑可以提供多个事件。"""
    def __init__(self, path, manifest, layout, max_length=640):
        """顺序扫描一次 JSONL，按场景保存字节偏移和事件序号，音频内容在训练时按需读取。"""
        self.max_length = max_length
        self.layout = layout
        self.path = Path(path)
        self.pool = {k:array("Q") for k in KINDS}
        self.modes = Counter()
        self.rows = array("Q")
        self.db = sqlite3.connect("")  # 每个进程独立的临时数据库
        self.db.execute("CREATE TABLE meta(id TEXT PRIMARY KEY, body TEXT)")
        if manifest:
            with open(manifest) as f:
                for line in f:
                    r = json.loads(line)
                    self.db.execute("INSERT INTO meta VALUES (?,?)",(r["id"],json.dumps(metadata(r))))
            self.db.commit()
        self.file = self.path.open("rb")
        offset = 0
        for line in self.file:
            self.rows.append(offset)
            _, _, events = self.parse(line,offset)
            for j,e in enumerate(events):
                self.modes[e.kind+"/"+e.mode+("/short" if e.short else "")] += 1
                self.pool[e.kind].append(offset*1024+j)
            offset += len(line)

    def parse(self,line,offset):
        """按 ID 合并上游标注并核对哈希。无 ID 的 Swift 样本以行偏移标识，仅供本文件定位。"""
        row = json.loads(line)
        row.setdefault("id", f"offset-{offset}")
        meta = metadata(row)
        found = self.db.execute("SELECT body FROM meta WHERE id=?", (row["id"],)).fetchone()
        if found:
            other = json.loads(found[0])
            if other.get("audio_sha256") and row.get("audio_sha256") and other["audio_sha256"] != row["audio_sha256"]:
                raise ValueError("manifest hash mismatch: "+row["id"])
            meta.update(other)
        ids,y = encode(row,self.layout,self.max_length)
        events = list(extract(y,meta))
        if len(events) >= 1024:
            raise ValueError("too many events per row")
        return row["id"],ids,events

    def get(self,key):
        """从索引还原原始行与行内事件编号，返回样本标识、输入序列和选定事件。"""
        offset,j = divmod(key,1024)
        self.file.seek(offset)
        name,ids,events = self.parse(self.file.readline(),offset)
        return name,ids,events[j]

    def sample(self,seed,counts):
        """用轮次种子按指定配额有放回抽样并打乱。所有进程共享同一列表，随后按进程分组。"""
        rng = random.Random(seed)
        keys = []
        for k,count in zip(KINDS,counts):
            if count and not self.pool[k]:
                raise ValueError(f"No {k} events in {self.path}. Check manifest and screening.state")
            keys.extend(rng.choices(self.pool[k],k=count))
        rng.shuffle(keys)
        return keys

    def supervised(self,seed):
        """为辅助交叉熵另抽一条真实历史序列，避免把模型刚刚采样的动作当作正确标签。"""
        self.file.seek(random.Random(seed).choice(self.rows))
        return encode(json.loads(self.file.readline()),self.layout,self.max_length)

    def close(self):
        """释放 JSONL 句柄和临时 SQLite 索引。"""
        self.file.close()
        self.db.close()
