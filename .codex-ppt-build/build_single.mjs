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

shape(s1,66,681,1468,147,"#FFFFFF",C.border,12);
txt(s1,"测试结果（待填）",87,698,230,34,18,C.on,true);
const hx=[88,385,700,1005,1320], labels=["运行日期 / 模型版本","策略快照","触发样本","开关对照","指标变化"];
for(let i=0;i<labels.length;i++){txt(s1,labels[i],hx[i],739,(hx[i+1]||1510)-hx[i]-12,29,15,C.ink,true);txt(s1,"待填",hx[i],778,(hx[i+1]||1510)-hx[i]-12,27,14,C.sub);}
await fs.mkdir(".codex-ppt-build",{recursive:true});
const png=await deck.export({slide:s1,format:"png",scale:1});
await fs.writeFile(".codex-ppt-build/single-slide.png",new Uint8Array(await png.arrayBuffer()));
await (await PresentationFile.exportPptx(deck)).save(".codex-ppt-build/single-draft.pptx");
