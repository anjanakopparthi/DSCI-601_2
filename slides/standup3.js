const pptxgen = require("pptxgenjs");
const T = require("./theme.js");
const {DARK,PRIMARY,ACCENT,LIGHT,TEXT,MUTED,GOLD,RED,GREEN,WHITE,RULE,W,H,M,
       titleBar,foot,card,statCard,bullets,chip} = T;

// ---- values that are still pending -------------------------------------
const ENG_SILVER_SILVER = "0.855";
const ENG_SILVER_GOLD   = "0.588";
// ------------------------------------------------------------------------

const p = new pptxgen();
p.defineLayout({name:"W",width:W,height:H}); p.layout="W";
let n = 0;
const S = () => { n++; return p.addSlide(); };

/* 1 ------------------------------------------------------------------ */
let s = S();
s.addShape("rect",{x:0,y:0,w:W,h:H,fill:{color:DARK}});
s.addText("STANDUP III  ·  1 DECEMBER 2026",{x:M,y:2.25,w:W-2*M,h:0.3,
  fontSize:12,color:ACCENT,bold:true,charSpacing:2});
s.addText("D5 complete: the Tamil inversion\nreplicates in a second architecture",
  {x:M,y:2.70,w:W-2*M,h:1.5,fontSize:36,color:WHITE,bold:true,lineSpacing:42});
s.addText("Anjana Kopparthi  ·  DSCI-601/602  ·  advisor Dr. Ashique KhudaBukhsh",
  {x:M,y:4.45,w:W-2*M,h:0.3,fontSize:13,color:"9FC6CC"});

/* 2 ------------------------------------------------------------------ */
s = S(); titleBar(s,"WHERE WE ARE","Five of six deliverables complete");
const rows = [
 ["D1","Fine-tuning framework + noise floor","done"],
 ["D2","In-domain pipeline + Tamil DAPT","done"],
 ["D3","Three-language label audit","done"],
 ["D4","Silver datasets","done"],
 ["D5","Cross-evaluation, both model families","today"],
 ["D6","Reports","final 10–15 Dec"],
];
rows.forEach((r,i)=>{
  const y = 1.55 + i*0.66;
  const hot = r[2]==="today";
  card(s,{x:M,y,w:W-2*M,h:0.54,fill: hot ? "EAF6F6" : WHITE});
  s.addText(r[0],{x:M+0.18,y,w:0.6,h:0.54,fontSize:13,bold:true,
    color: hot?PRIMARY:MUTED,valign:"middle"});
  s.addText(r[1],{x:M+0.9,y,w:7.6,h:0.54,fontSize:13,color:TEXT,valign:"middle"});
  chip(s,{x:W-M-1.9,y:y+0.12,w:1.6,h:0.3,text:r[2].toUpperCase(),
    fill: hot?ACCENT:LIGHT, color: hot?DARK:MUTED, size:9});
});
foot(s,"Standup III · D5",n);

/* 3 ------------------------------------------------------------------ */
s = S(); titleBar(s,"RECAP · DEMOS II","What I claimed three weeks ago");
s.addImage({path:"cross_evaluation.png",x:1.15,y:1.45,w:11.0,h:4.23});
s.addText("A model trained on HopeEDI's Tamil labels scored higher against an independent LLM's labels than against its own.",
  {x:M,y:5.95,w:W-2*M,h:0.5,fontSize:15,color:TEXT});
foot(s,"XLM-R only · single seed",n);

/* 5 ------------------------------------------------------------------ */
s = S(); titleBar(s,"D5 · MuRIL","The second architecture does the same thing");
s.addImage({path:"heatmaps_muril.png",x:0.75,y:1.45,w:11.8,h:4.30});
s.addText("Tamil is the only language where the penalty is positive — in both model families.",
  {x:M,y:5.88,w:W-2*M,h:0.4,fontSize:15,color:TEXT,bold:true});
s.addText("Re-measured with matched recipes and three seeds: XLM-R Tamil +0.138 \u2192 +0.101 \u00b1 0.002, same conclusion.",
  {x:M,y:6.30,w:W-2*M,h:0.32,fontSize:11.5,color:MUTED,italic:true});
foot(s,"MuRIL · test macro F1",n);

/* 6 ------------------------------------------------------------------ */
s = S(); titleBar(s,"BOTH FAMILIES","Transfer penalty by language");
const pen = [
  ["Malayalam","−0.095","−0.198 ± 0.004",false],
  ["English",  "−0.200","−0.227",        false],
  ["Tamil",    "+0.101 ± 0.002","+0.082 ± 0.016",true],
];
s.addText("XLM-R",{x:5.3,y:1.55,w:3.2,h:0.3,fontSize:12,bold:true,color:MUTED,align:"center"});
s.addText("MuRIL",{x:8.8,y:1.55,w:3.2,h:0.3,fontSize:12,bold:true,color:MUTED,align:"center"});
pen.forEach((r,i)=>{
  const y = 2.05 + i*1.05;
  card(s,{x:M,y,w:W-2*M,h:0.9,fill: r[3] ? "FDF4E0" : WHITE});
  s.addText(r[0],{x:M+0.3,y,w:3.6,h:0.9,fontSize:16,bold:true,
    color: r[3]?RED:TEXT,valign:"middle"});
  s.addText(r[1],{x:5.3,y,w:3.2,h:0.9,fontSize:18,bold:true,
    color: r[3]?RED:PRIMARY,align:"center",valign:"middle"});
  s.addText(r[2],{x:8.8,y,w:3.2,h:0.9,fontSize:18,bold:true,
    color: r[3]?RED:PRIMARY,align:"center",valign:"middle"});
});
s.addText("Negative = the expected cost of switching label conventions. Tamil reverses sign in both.",
  {x:M,y:5.45,w:W-2*M,h:0.4,fontSize:14,color:TEXT});
foot(s,"gold-trained model, both test sets · seed spread 0.0342",n);

/* 8 ------------------------------------------------------------------ */
s = S(); titleBar(s,"PICKING A MODEL","Trained and tested on silver");
s.addText("XLM-R",{x:5.3,y:1.55,w:3.2,h:0.3,fontSize:12,bold:true,color:MUTED,align:"center"});
s.addText("MuRIL",{x:8.8,y:1.55,w:3.2,h:0.3,fontSize:12,bold:true,color:MUTED,align:"center"});
const sil = [["Malayalam","0.865","0.808"],["English","0.874",ENG_SILVER_SILVER],
             ["Tamil","0.841","0.813"]];
sil.forEach((r,i)=>{
  const y = 2.05 + i*0.95;
  card(s,{x:M,y,w:W-2*M,h:0.8});
  s.addText(r[0],{x:M+0.3,y,w:3.6,h:0.8,fontSize:15,bold:true,color:TEXT,valign:"middle"});
  s.addText(r[1],{x:5.3,y,w:3.2,h:0.8,fontSize:17,bold:true,color:PRIMARY,align:"center",valign:"middle"});
  s.addText(r[2],{x:8.8,y,w:3.2,h:0.8,fontSize:17,bold:true,color:MUTED,align:"center",valign:"middle"});
});
s.addText("XLM-R is ahead in all three languages — and 0.841 on Tamil against a benchmark that caps at 0.64.",
  {x:M,y:5.1,w:W-2*M,h:0.6,fontSize:15,color:TEXT,bold:true});
foot(s,"silver-trained → silver test · single seed",n);

/* 9 ------------------------------------------------------------------ */
s = S(); titleBar(s,"NEXT","Between now and the final report");
const nx = [
 ["This week","DAPT on the winner","Does continued pretraining lift XLM-R past 0.841? D2 says expect a null — the silver data already closes the domain gap.",ACCENT],
 ["This week","English sweep","The one language with no dev-selected rate. Removes the dagger from the results table.",ACCENT],
 ["10–15 Dec","Final report + code release","Paper is drafted; changes marked for review.",LIGHT],
];
nx.forEach((r,i)=>{
  const y=1.6+i*1.5;
  card(s,{x:M,y,w:W-2*M,h:1.3});
  chip(s,{x:M+0.25,y:y+0.22,w:1.5,h:0.3,text:r[0].toUpperCase(),fill:r[3],
    color: r[3]===LIGHT?MUTED:DARK,size:9});
  s.addText(r[1],{x:M+2.0,y:y+0.14,w:9.5,h:0.35,fontSize:15,bold:true,color:TEXT});
  s.addText(r[2],{x:M+2.0,y:y+0.55,w:9.5,h:0.6,fontSize:12,color:MUTED});
});
foot(s,"Standup III",n);

p.writeFile({fileName:"Standup3_Kopparthi.pptx"}).then(()=>console.log("slides:",n));
