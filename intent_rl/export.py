"""将筛选出的头装回原四态基座，输出独立 checkpoint。"""
import argparse
from pathlib import Path
import torch
from .features import load_model


def main():
    """不覆盖已有模型，原始基座须与训练配置一致。"""
    p = argparse.ArgumentParser()
    p.add_argument('head',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    import json
    cfg = json.loads((args.head.parent.parent/'config.json').read_text())
    model = load_model(cfg['model'])
    model.intent_head.load_state_dict(torch.load(args.head,map_location='cpu',weights_only=True))
    args.output.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(args.output)
    from transformers import AutoTokenizer
    if (Path(cfg['model'])/'tokenizer_config.json').exists():
        AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True).save_pretrained(args.output)


if __name__ == '__main__':
    main()
