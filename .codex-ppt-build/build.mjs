import fs from "node:fs/promises";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const deck = Presentation.create({slideSize:{width:1600,height:900}});
const FONT = "PingFang SC";
const C = {bg:"#F7F9FC",ink:"#17324D",sub:"#536C83",on:"#157FAA",off:"#9AAABA",border:"#CAD7E2",green:"#16846E",pale:"#EAF4FA",gray:"#F0F3F6"};
function shape(slide,x,y,w,h,fill="#FFFFFF",stroke=C.border,r=12){
  return slide.shapes.add({geometry:r?"roundRect":"rect",position:{left:x,top:y,width:w,height:h},fill,line:{style:"solid",fill:stroke,width:1.4}});
}
function txt(slide,value,x,y,w,h,size=23,color=C.ink,bold=false){
  const s=slide.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{style:"solid",fill:"none",width:0}});
  s.text=value;s.text.style={fontFamily:FONT,fontSize:`${size}pt`,color,bold,verticalAlignment:"middle"};return s;
}
function hline(slide,x1,x2,y,color=C.on,dashed=false,thick=4){
  if(!dashed){shape(slide,x1,y,x2-x1,thick,color,color,0);return;}
  for(let x=x1;x<x2;x+=19)shape(slide,x,y,Math.min(10,x2-x),thick,color,color,0);
}
function vline(slide,x,y1,y2,color=C.on,dashed=false,thick=4){
  if(!dashed){shape(slide,x,y1,thick,y2-y1,color,color,0);return;}
  for(let y=y1;y<y2;y+=17)shape(slide,x,y,thick,Math.min(9,y2-y),color,color,0);
}
function node(slide,x,y,w,h,num,title,body){
  shape(slide,x,y,w,h,"#FFFFFF",C.border,13);
  shape(slide,x,y,10,h,C.on,C.on,0);
  txt(slide,num,x+24,y+18,w-40,26,15,C.on,true);
  txt(slide,title,x+24,y+52,w-40,48,23,C.ink,true);
  txt(slide,body,x+24,y+107,w-40,h-118,15,C.sub,false);
}
function pill(slide,x,y,w,label,on,detail){
  const color=on?C.on:C.off;
  shape(slide,x,y,w,86,on?"#E9F4F9":C.gray,color,10);
  txt(slide,label,x+14,y+11,w-28,31,16,on?C.ink:C.sub,true);
  txt(slide,detail,x+14,y+44,w-28,26,12,C.sub);
  return {cx:x+w/2,top:y,bottom:y+86,on};
}

const s1=deck.slides.add();s1.background.fill=C.bg;
txt(s1,"语义 VAD：裸模五态到对外五态",66,41,1200,58,34,C.ink,true);
txt(s1,"策略位置与当前开关 · 2026-12-02 10:29 HKT",68,104,1120,33,17,C.sub);
shape(s1,1260,54,21,7,C.on,C.on,0);txt(s1,"当前启用",1290,46,134,25,14,C.sub);
for(let x=1260;x<1281;x+=10)shape(s1,x,91,6,7,C.off,C.off,0);
txt(s1,"当前关闭",1290,83,134,25,14,C.sub);
const xs=[65,377,689,1001,1313],nw=224,ny=215,nh=212;
node(s1,xs[0],ny,nw,nh,"01","裸模输出","每块五态 logits\n+ 音频位置");
node(s1,xs[1],ny,nw,nh,"02","分数选择","偏移 / 门控 / FSM\n→ 最高分");
node(s1,xs[2],ny,nw,nh,"03","块级修正","按上下文改选五态\n记录触发原因");
node(s1,xs[3],ny,nw,nh,"04","跨块端点","候选 / 等待\n确认 / 撤回");
node(s1,xs[4],ny,nw,nh,"05","对外服务","逐块处理后五态\n+ 端点事件");
for(let i=0;i<4;i++){hline(s1,xs[i]+nw+9,xs[i+1]-11,ny+105,C.ink,false,4);}
const p1=pill(s1,66,535,222,"结束分数偏移","on","+1.25");
const p2=pill(s1,304,535,214,"条件加分门",false,"阈值 0.0");
const p3=pill(s1,534,535,214,"简化 / 表格 FSM",false,"两者均关闭");
const p4=pill(s1,764,535,224,"突然静音裁决",true,"nonidle→idle");
const p5=pill(s1,1004,535,214,"置信度修正",false,"0.75 / 0.5");
const p6=pill(s1,1234,535,300,"结束确认窗",true,"240 ms · round");
for(const [p,target] of [[p1,489],[p2,489],[p3,489],[p4,801],[p5,801],[p6,1113]]){
  vline(s1,p.cx,ny+nh+9,535,p.on?C.on:C.off,!p.on,3);
  hline(s1,Math.min(p.cx,target),Math.max(p.cx,target),ny+nh+9,p.on?C.on:C.off,!p.on,3);
}
shape(s1,66,683,1468,139,"#FFFFFF",C.border,12);
txt(s1,"输出原则",88,704,200,35,18,C.on,true);
txt(s1,"关闭的规则不会修改当前块。文件结束不会自动变成 complete；候选 complete 需走确认窗。",88,744,1390,40,19,C.ink);
txt(s1,"完整策略及参数：docs/推理与后处理策略概览.md      活跃配置：config/policy/inference_policy.json",88,788,1390,25,14,C.sub);

const si=deck.slides.add();si.background.fill=C.bg;
txt(si,"各环节可选策略与当前状态",66,41,1300,58,34,C.ink,true);
txt(si,"蓝色为启用，灰色为关闭；参数与触发条件见同目录策略文档",68,105,1350,32,17,C.sub);
const inventories=[
  {x:66,w:455,title:"分数选择",items:[
    ["结束分数偏移 +1.25",true],["条件加分门 · 阈值 0.0",false],["简化 FSM",false],["表格 FSM",false],["置信度修正 · 0.75 / 0.5",false]]},
  {x:549,w:455,title:"逐块状态修正",items:[
    ["nonidle→idle 裁决",true],["过长 nonidle 修正 · 3 块",false],["原始 complete 门 · 0.5",false],["首块 nonidle 保护",false],["无效分数兜底 → idle",true]]},
  {x:1032,w:502,title:"跨块端点与重置",items:[
    ["结束确认窗 · 240 ms",true],["候选后重置",false],["撤回反馈 → incomplete",true],["持续语音撤回¹",false],["incomplete 静音等待 · 8 块",false],["backchannel 等待规则",false],["起点保护",false],["全 idle 段处理¹",false],["确认后续说恢复¹",false],["长 idle / 长历史重置",false],["低能量误判重置",false],["单轮模式",false]]},
];
for(const group of inventories){
  shape(si,group.x,179,group.w,585,"#FFFFFF",C.border,13);
  txt(si,group.title,group.x+21,194,group.w-42,42,22,C.ink,true);
  group.items.forEach(([label,on],i)=>{
    const y=251+i*40;
    shape(si,group.x+23,y+11,12,12,on?C.on:C.off,on?C.on:C.off,0);
    txt(si,label,group.x+50,y,group.w-75,34,15,on?C.ink:C.sub,on);
  });
}
txt(si,"¹ 当前在线服务缺少所需声学 VAD 事件，无法开启；其它关闭项可在验证依赖条件后配置。",69,803,1450,35,16,C.sub);

const s2=deck.slides.add();s2.background.fill=C.bg;
txt(s2,"策略分组与待填测试结果",66,40,1300,62,34,C.ink,true);
txt(s2,"每次测试对照 statistics.json；下表暂不填写效果结论",68,105,1400,32,17,C.sub);
const cols=[66,372,782,1044,1305,1534];
const heads=["处理环节","策略 / 当前配置","触发样本","开关对照结果","指标变化"];
for(let i=0;i<heads.length;i++){shape(s2,cols[i],183,cols[i+1]-cols[i],70,"#DCECF5",C.border,0);txt(s2,heads[i],cols[i]+13,200,cols[i+1]-cols[i]-20,33,17,C.ink,true);}
const rows=[
  ["分数选择","complete 偏移 +1.25；门控关","待填","待填","待填"],
  ["状态转移","简化 FSM 关；表格 FSM 关","待填","待填","待填"],
  ["块级修正","突然静音裁决开；其他关","待填","待填","待填"],
  ["跨块端点","确认窗 240 ms；round","待填","待填","待填"],
  ["输出统计","五态计数 / 端点 / 错误","待填","待填","待填"],
];
for(let r=0;r<rows.length;r++){
  const y=253+r*96;
  for(let i=0;i<5;i++){
    shape(s2,cols[i],y,cols[i+1]-cols[i],96,r%2?"#FFFFFF":"#F8FBFD",C.border,0);
    txt(s2,rows[r][i],cols[i]+13,y+16,cols[i+1]-cols[i]-25,65,i===1?15:17,i>=2?C.sub:C.ink,i===0);
  }
}
shape(s2,66,765,1468,75,"#FFF4E3","#DAB96F",10);
txt(s2,"填写规则：记录运行日期、模型路径/版本标签、策略快照指纹及样本数；分别比较开/关，不能只填“服务启动成功”。",84,780,1420,45,17,C.ink);

await fs.mkdir(".codex-ppt-build",{recursive:true});
for(const [i,s] of deck.slides.items.entries()){
  const png=await deck.export({slide:s,format:"png",scale:1});
  await fs.writeFile(`.codex-ppt-build/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(deck)).save(".codex-ppt-build/draft.pptx");
