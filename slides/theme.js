// Shared palette and layout helpers -- same grammar as Demos I and Standup II.
const DARK="083D4A", PRIMARY="028090", ACCENT="02C39A", LIGHT="EAF6F6",
      TEXT="1B2B33", MUTED="5E7079", GOLD="E8B14E", RED="C9553D",
      GREEN="1B7A4B", WHITE="FFFFFF", RULE="C9DDDD";
const W=13.333, H=7.5, M=0.62;

function titleBar(s, kicker, title){
  s.addShape("rect",{x:0,y:0,w:W,h:1.18,fill:{color:DARK}});
  s.addText(kicker,{x:M,y:0.14,w:W-2*M,h:0.26,fontSize:11,color:ACCENT,
    bold:true,charSpacing:1.6});
  s.addText(title,{x:M,y:0.40,w:W-2*M,h:0.62,fontSize:25,color:WHITE,bold:true});
}
function foot(s, left, n){
  s.addShape("rect",{x:0,y:H-0.42,w:W,h:0.42,fill:{color:LIGHT}});
  s.addText(left,{x:M,y:H-0.38,w:W-2.2,h:0.3,fontSize:9.5,color:MUTED});
  s.addText(String(n),{x:W-1.2,y:H-0.38,w:0.6,h:0.3,fontSize:9.5,color:MUTED,
    align:"right"});
}
function card(s,{x,y,w,h,fill=WHITE,line=RULE}){
  s.addShape("roundRect",{x,y,w,h,fill:{color:fill},line:{color:line,width:1},
    rectRadius:0.06});
}
function statCard(s,{x,y,w,h=1.0,value,label,color=PRIMARY}){
  card(s,{x,y,w,h});
  s.addText(value,{x:x+0.1,y:y+0.08,w:w-0.2,h:0.44,fontSize:21,bold:true,
    color,align:"center"});
  s.addText(label,{x:x+0.08,y:y+0.52,w:w-0.16,h:0.4,fontSize:9.5,color:MUTED,
    align:"center",valign:"top"});
}
function bullets(s,items,{x,y,w,h,size=13,gap=6}){
  s.addText(items.map(t=>({text:t,options:{bullet:{code:"2022"},
    breakLine:true,paraSpaceAfter:gap}})),
    {x,y,w,h,fontSize:size,color:TEXT,lineSpacing:19});
}
function chip(s,{x,y,w=1.5,h=0.3,text,fill=ACCENT,color=DARK,size=9.5}){
  s.addShape("roundRect",{x,y,w,h,fill:{color:fill},line:{color:fill},
    rectRadius:0.14});
  s.addText(text,{x,y,w,h,fontSize:size,bold:true,color,align:"center",
    valign:"middle"});
}
function changeNote(s,{x,y,w,text}){
  s.addShape("roundRect",{x,y,w,h:0.62,fill:{color:"FFF6E3"},
    line:{color:GOLD,width:1},rectRadius:0.06});
  s.addText([{text:"CHANGED SINCE STANDUP II   ",options:{bold:true,color:"9A6B10",fontSize:9}},
             {text,options:{color:TEXT,fontSize:11}}],
    {x:x+0.14,y:y+0.06,w:w-0.28,h:0.5,valign:"middle"});
}
module.exports={DARK,PRIMARY,ACCENT,LIGHT,TEXT,MUTED,GOLD,RED,GREEN,WHITE,RULE,
  W,H,M,titleBar,foot,card,statCard,bullets,chip,changeNote};
