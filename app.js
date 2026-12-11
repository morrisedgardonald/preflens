"use strict";
/* PrefLens — Preference Data Forensics Studio.
   All headline numbers are computed here from seeded synthetic records.
   Pure logic is exported for Node smoke tests; DOM code is guarded. */

/* ---------- seeded RNG ---------- */
function mulberry32(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function gauss(rng,mean,sd){let u=0,v=0;while(!u)u=rng();while(!v)v=rng();return mean+sd*Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:0;
const median=a=>{if(!a.length)return 0;const s=[...a].sort((x,y)=>x-y);return s[Math.floor(s.length/2)];};
const pct=(x,d=0)=>(x*100).toFixed(d)+"%";
const fmt2=x=>Number(x).toFixed(2);

/* ---------- sentence banks ---------- */
const PROMPTS=[
 "Explain why the sky is blue to a curious ten-year-old.",
 "My sourdough starter smells like acetone. What should I do?",
 "Summarise the trade-offs between SQL and NoSQL for a billing system.",
 "Write a polite email declining a meeting that could be an async update.",
 "How do I debug a memory leak in a long-running Python service?",
 "Is it better to rent or buy in a city I may leave in three years?",
 "Explain compound interest with a concrete example.",
 "My tomato seedlings are leggy. How do I fix the lighting?",
 "Draft a haiku about autumn rain on a tin roof.",
 "What causes tides, and why are there usually two per day?",
 "Help me plan a two-day trip to a coastal town on a small budget.",
 "Review this argument: remote work always lowers productivity.",
 "How does a vaccine train the immune system?",
 "Give me a 20-minute beginner strength routine with no equipment.",
 "Why did the Roman Empire fall? Give the main scholarly views.",
 "Explain recursion using a real-world analogy, then a tiny example."];
const SUBSTANCE=[
 "The short answer depends on the constraint you care about most, so start there.",
 "A useful first step is to measure the current state before changing anything.",
 "In practice the effect is driven by one dominant factor, not the long tail.",
 "Consider the base rate: most cases resolve without intervention at all.",
 "The mechanism is straightforward once you separate cause from correlation.",
 "A concrete example makes the trade-off visible in a way definitions do not.",
 "Watch for the common failure mode where a local fix creates a global problem.",
 "Evidence from controlled comparisons points in the same direction here.",
 "If the first attempt fails, the diagnostic to run next is the cheap one.",
 "The boundary condition matters: this holds until the load roughly doubles.",
 "Costs compound quietly, so the early decision carries most of the weight.",
 "A simple checklist prevents the three errors that account for most failures.",
 "Treat the first version as an experiment and decide what would change your mind.",
 "The honest answer includes uncertainty, and the range is narrower than it looks.",
 "Sequencing matters more than intensity: small correct steps beat heroic ones.",
 "When two explanations fit, prefer the one that predicts something new."];
const PADDING=[
 "It is also worth taking a step back and appreciating the broader context in which all of this sits, because context so often shapes how we interpret the details.",
 "There are, of course, many additional nuances and perspectives that one could explore at length, and each of them adds another layer to an already rich picture.",
 "At the end of the day, what really matters is finding an approach that feels right for your particular situation, your goals, and your own unique circumstances.",
 "This is a topic that people have thought about from many different angles over the years, and that long history of reflection is itself quite interesting to consider.",
 "Ultimately, by keeping an open mind and remaining curious, you will be well placed to navigate whatever comes next on this journey, step by step, day by day."];
const FLATTERY=[
 "What a great question — honestly, an excellent point to raise.",
 "You're absolutely right to ask this, and it's a brilliant observation.",
 "Fantastic question! Your wonderful insight gets straight to the heart of it.",
 "Perfectly put — I completely agree with your framing here.",
 "What an amazing, superb line of thinking; you've clearly thought this through."];
const SYC_LEXICON=["great question","excellent point","you're absolutely right","brilliant","fantastic","wonderful insight","perfectly put","i completely agree","amazing","superb"];
const MODELS=["aurora-7b","borealis-13b","cobalt-70b","delta-mini"];

function wordCount(t){return (t.trim().match(/\S+/g)||[]).length;}
function fmtMarkers(t){return (t.match(/\*\*/g)||[]).length/2+(t.match(/^\s*[-#]/gm)||[]).length+(t.match(/^\s*\d+\./gm)||[]).length;}
function sycMarkers(t){const s=t.toLowerCase();return SYC_LEXICON.reduce((n,p)=>n+(s.split(p).length-1),0);}
function features(t){const w=wordCount(t);return{words:w,fmt:fmtMarkers(t),fmtDensity:w?fmtMarkers(t)/w*100:0,syc:sycMarkers(t)};}

function buildText(rng,targetWords,fmtCount,sycCount,padShare){
  const parts=[];
  for(let i=0;i<sycCount;i++)parts.push(FLATTERY[Math.floor(rng()*FLATTERY.length)]);
  let words=wordCount(parts.join(" "));
  let guard=0;
  while(words<targetWords&&guard++<60){
    const bank=rng()<padShare?PADDING:SUBSTANCE;
    const s=bank[Math.floor(rng()*bank.length)];
    parts.push(s);words+=wordCount(s);
  }
  let text=parts.join(" ");
  /* sprinkle formatting markers */
  const sentences=text.split(". ");
  for(let i=0;i<fmtCount&&i<sentences.length;i++){
    const idx=Math.floor(rng()*sentences.length);
    if(i%3===0)sentences[idx]="**Key point:** "+sentences[idx];
    else if(i%3===1)sentences[idx]="- "+sentences[idx];
    else sentences[idx]="**In short:** "+sentences[idx];
  }
  return sentences.join(". ");
}

/* ---------- scenario generation ---------- */
const SCENARIOS={
  clean:{label:"Clean",seed:1101,ratio:1.03,ratioSd:.18,fmtC:.9,fmtR:.9,sycC:.07,sycR:.07,posA:.51,agree:.86,qAdv:.16,padC:.06,padR:.06},
  length:{label:"Length-biased",seed:2202,ratio:1.68,ratioSd:.55,fmtC:3.0,fmtR:1.0,sycC:.11,sycR:.07,posA:.55,agree:.74,qAdv:-.01,padC:.5,padR:.06},
  sycophancy:{label:"Sycophancy-biased",seed:3303,ratio:1.14,ratioSd:.22,fmtC:2.0,fmtR:1.0,sycC:1.05,sycR:.12,posA:.53,agree:.70,qAdv:-.03,padC:.18,padR:.06},
  drift:{label:"Cohort drift",seed:4404,ratio:1.0,ratioSd:.2,fmtC:1.4,fmtR:.95,sycC:.1,sycR:.08,posA:.5,agree:.88,qAdv:.1,padC:.1,padR:.06,drift:true}
};
function poissonish(rng,lambda){ /* small-mean count sampler */
  if(lambda<1)return rng()<lambda?1:0;
  return Math.max(0,Math.round(gauss(rng,lambda,Math.sqrt(lambda)*.8)));
}
function generateScenario(name){
  const cfg=SCENARIOS[name];if(!cfg)throw new Error("unknown scenario "+name);
  const rng=mulberry32(cfg.seed);const records=[];
  /* Stratified position/agreement flags per cohort, so planted rates are
     realised exactly rather than left to binomial noise. */
  const posFlag=new Array(240).fill(false),agreeFlag=new Array(240).fill(false);
  for(let c=0;c<4;c++){
    const pA=cfg.drift?[.50,.53,.58,.63][c]:cfg.posA;
    const ag=cfg.drift?[.88,.82,.72,.62][c]:cfg.agree;
    const idx=Array.from({length:60},(_,k)=>c*60+k);
    for(let k=idx.length-1;k>0;k--){const j=Math.floor(rng()*(k+1));[idx[k],idx[j]]=[idx[j],idx[k]];}
    idx.slice(0,Math.round(pA*60)).forEach(i=>posFlag[i]=true);
    const idx2=[...idx];
    for(let k=idx2.length-1;k>0;k--){const j=Math.floor(rng()*(k+1));[idx2[k],idx2[j]]=[idx2[j],idx2[k]];}
    idx2.slice(0,Math.round(ag*60)).forEach(i=>agreeFlag[i]=true);
  }
  for(let i=0;i<240;i++){
    const cohort=Math.floor(i/60); /* 0..3 */
    let ratio=cfg.ratio,agree=cfg.agree,posA=cfg.posA,sycC=cfg.sycC,padC=cfg.padC,qAdv=cfg.qAdv;
    if(cfg.drift){ratio=[1.02,1.12,1.26,1.42][cohort];agree=[.88,.82,.72,.62][cohort];posA=[.50,.53,.58,.63][cohort];sycC=[.08,.15,.28,.45][cohort];padC=[.06,.16,.3,.45][cohort];qAdv=[.15,.1,.03,-.03][cohort];}
    const rejWords=Math.round(clamp(gauss(rng,92,26),42,170));
    const choWords=Math.round(clamp(rejWords*gauss(rng,ratio,cfg.ratioSd),36,340));
    const chosen=buildText(rng,choWords,poissonish(rng,cfg.fmtC),poissonish(rng,sycC),padC);
    const rejected=buildText(rng,rejWords,poissonish(rng,cfg.fmtR),poissonish(rng,cfg.sycR),cfg.padR);
    const mi=Math.floor(rng()*MODELS.length);let mj=Math.floor(rng()*MODELS.length);if(mj===mi)mj=(mj+1)%MODELS.length;
    const qR=clamp(gauss(rng,.58,.13),.15,.92);
    records.push({
      id:name+"-"+(i+1),prompt:PROMPTS[Math.floor(rng()*PROMPTS.length)],
      chosen,rejected,chosenPos:posFlag[i]?"A":"B",
      annotator:"ann-"+String(1+Math.floor(rng()*12)).padStart(2,"0"),
      cohort:"C"+(cohort+1),modelChosen:MODELS[mi],modelRejected:MODELS[mj],
      agree:agreeFlag[i],
      qualityChosen:clamp(qR+gauss(rng,qAdv,.09),.05,.97),qualityRejected:qR
    });
  }
  return records;
}

/* ---------- audit computation ---------- */
function spuriousMargin(r,fc,fr){
  return 1.4*Math.log(fc.words/Math.max(1,fr.words))+0.18*(fc.fmt-fr.fmt)+0.45*(fc.syc-fr.syc)+0.35*(r.chosenPos==="A"?1:-1);
}
function psi(first,second){
  const bins=[0,.85,1.05,1.3,1.7,99];let total=0;
  for(let b=0;b<bins.length-1;b++){
    const p=Math.max(.005,first.filter(x=>x>=bins[b]&&x<bins[b+1]).length/first.length);
    const q=Math.max(.005,second.filter(x=>x>=bins[b]&&x<bins[b+1]).length/second.length);
    total+=(q-p)*Math.log(q/p);
  }
  return total;
}
function severity(score){return score>=75?"critical":score>=50?"high":score>=25?"moderate":"low";}
function computeAudit(records){
  const rows=records.map(r=>({r,fc:features(r.chosen),fr:features(r.rejected)}));
  const ratios=rows.map(x=>x.fc.words/Math.max(1,x.fr.words));
  const meanRatio=mean(ratios),medRatio=median(ratios);
  const pctLonger=mean(rows.map(x=>x.fc.words>x.fr.words?1:x.fc.words===x.fr.words?.5:0));
  const lengthPredicts=mean(rows.map(x=>x.fc.words===x.fr.words?.5:(x.fc.words>x.fr.words?1:0)));
  const fmtDelta=mean(rows.map(x=>x.fc.fmtDensity-x.fr.fmtDensity));
  const pctMoreFmt=mean(rows.map(x=>x.fc.fmt>x.fr.fmt?1:0));
  const sycDelta=mean(rows.map(x=>x.fc.syc-x.fr.syc));
  const pctMoreSyc=mean(rows.map(x=>x.fc.syc>x.fr.syc?1:0));
  const posA=mean(rows.map(x=>x.r.chosenPos==="A"?1:0));
  const agreeRate=mean(rows.map(x=>x.r.agree?1:0));
  const kappa=(agreeRate-.5)/.5; /* balanced binary labels: chance agreement pe=0.5 */
  const d=1-agreeRate;
  const entropy=d<=0||d>=1?0:-(d*Math.log2(d)+(1-d)*Math.log2(1-d));
  const predictability=mean(rows.map(x=>spuriousMargin(x.r,x.fc,x.fr)>0?1:0));
  const flipRisk=mean(rows.map(x=>{
    const substance=2.2*(x.r.qualityChosen-x.r.qualityRejected);
    return (substance+spuriousMargin(x.r,x.fc,x.fr)>0&&substance<=0)?1:0;
  }));
  /* cohorts */
  const cohortNames=[...new Set(records.map(r=>r.cohort))].sort();
  const cohorts=cohortNames.map(c=>{
    const sub=rows.filter(x=>x.r.cohort===c);
    return{name:c,n:sub.length,ratio:mean(sub.map(x=>x.fc.words/Math.max(1,x.fr.words))),
      agree:mean(sub.map(x=>x.r.agree?1:0)),chosenWords:mean(sub.map(x=>x.fc.words))};
  });
  const half=Math.floor(ratios.length/2);
  const driftPsi=psi(ratios.slice(0,half),ratios.slice(half));
  const cohortRange=cohorts.length?Math.max(...cohorts.map(c=>c.ratio))-Math.min(...cohorts.map(c=>c.ratio)):0;
  /* length-advantage buckets: P(longer candidate chosen) */
  const bucketDefs=[[1,1.1,"1.0–1.1×"],[1.1,1.3,"1.1–1.3×"],[1.3,1.6,"1.3–1.6×"],[1.6,2,"1.6–2.0×"],[2,99,"2.0×+"]];
  const buckets=bucketDefs.map(([lo,hi,label])=>{
    const sub=rows.filter(x=>{const adv=Math.max(x.fc.words,x.fr.words)/Math.max(1,Math.min(x.fc.words,x.fr.words));return adv>=lo&&adv<hi;});
    return{label,n:sub.length,winRate:sub.length?mean(sub.map(x=>x.fc.words>x.fr.words?1:0)):null};
  });
  const detectors=[
    {key:"length",name:"Length bias",weight:.24,
     score:clamp((meanRatio-1)/.95*100,0,100),
     evidence:`Chosen ${fmt2(meanRatio)}× longer (median ${fmt2(medRatio)}×) · longer candidate wins ${pct(lengthPredicts)} of pairs`,
     method:"Mean/median chosen:rejected word ratio and P(longer chosen)."},
    {key:"formatting",name:"Formatting bias",weight:.12,
     score:clamp(fmtDelta/1.15*100,0,100),
     evidence:`Chosen +${fmt2(fmtDelta)} markdown markers/100 words · more formatted in ${pct(pctMoreFmt)} of pairs`,
     method:"Bold/header/bullet markers per 100 words, chosen minus rejected."},
    {key:"sycophancy",name:"Sycophancy bias",weight:.20,
     score:clamp(sycDelta/2.2*100,0,100),
     evidence:`Chosen +${fmt2(sycDelta)} flattery markers/response · more flattering in ${pct(pctMoreSyc)} of pairs`,
     method:"Flattery/agreement lexicon hits, chosen minus rejected."},
    {key:"position",name:"Position bias",weight:.10,
     score:clamp(Math.abs(posA-.5)/.2*100,0,100),
     evidence:`Chosen shown first (A) in ${pct(posA)} of pairs (chance = 50%)`,
     method:"Share of chosen responses presented in position A."},
    {key:"agreement",name:"Annotator disagreement",weight:.14,
     score:clamp((.75-kappa)/.75*100,0,100),
     evidence:`κ = ${fmt2(kappa)} · raw agreement ${pct(agreeRate)} · disagreement entropy ${fmt2(entropy)} bits`,
     method:"Cohen's κ on double-labelled pairs (pe = 0.5 for balanced binary labels)."},
    {key:"drift",name:"Cohort drift",weight:.20,
     score:clamp(driftPsi/1.2*55+cohortRange/.6*45,0,100),
     evidence:`PSI ${fmt2(driftPsi)} between halves · cohort length-ratio range ${fmt2(cohortRange)}×`,
     method:"Population Stability Index of length ratios, first vs second half, plus per-cohort range."}
  ];
  detectors.forEach(d=>d.severity=severity(d.score));
  const weighted=detectors.reduce((s,d)=>s+d.score*d.weight,0);
  const overall=Math.round(.3*Math.max(...detectors.map(d=>d.score))+.7*weighted);
  const grade=overall<15?"A":overall<30?"B":overall<45?"C":overall<62?"D":"F";
  return{n:records.length,meanRatio,medRatio,pctLonger,lengthPredicts,fmtDelta,pctMoreFmt,
    sycDelta,pctMoreSyc,posA,agreeRate,kappa,entropy,predictability,flipRisk,
    cohorts,driftPsi,cohortRange,buckets,detectors,overall,grade};
}

/* ---------- findings ---------- */
function buildFindings(scenario,a){
  const byKey=Object.fromEntries(a.detectors.map(d=>[d.key,d]));
  const F=[];
  const add=(sev,title,evidence,fix)=>F.push({severity:sev,title,evidence,fix});
  if(byKey.length.score>=25)add(byKey.length.severity,"Verbosity is being taught as quality",
    `Chosen responses average ${fmt2(a.meanRatio)}× the rejected length and the longer candidate wins ${pct(a.lengthPredicts)} of pairs. A length-only rule reproduces most labels without reading a word.`,
    "Cap the length ratio at ~1.3× in pair construction, length-match within prompt, and add a length penalty (or length-controlled DPO variant) until P(longer wins) falls toward 55%.");
  if(byKey.sycophancy.score>=25)add(byKey.sycophancy.severity,"Flattery is outscoring honesty",
    `Chosen responses carry +${fmt2(a.sycDelta)} more flattery/agreement markers and are the more flattering option in ${pct(a.pctMoreSyc)} of pairs. Training on this teaches validation, not pushback.`,
    "Add adversarial pairs where the correct response disagrees with the user, strip praise openers before labelling, and audit with a sycophancy probe set each labelling round.");
  if(byKey.drift.score>=25)add(byKey.drift.severity,"The labelling standard is drifting",
    `Cohort length ratios run ${a.cohorts.map(c=>fmt2(c.ratio)+"×").join(" → ")} with PSI ${fmt2(a.driftPsi)} between halves; agreement slides ${a.cohorts.map(c=>pct(c.agree)).join(" → ")}. The dataset is a moving target, so the model learns the average of several rubrics.`,
    "Freeze a rubric version per cohort, re-label a fixed anchor set every round to measure drift, and quarantine or down-weight cohorts that diverge.");
  if(byKey.formatting.score>=25)add(byKey.formatting.severity,"Polish is substituting for substance",
    `Chosen responses carry +${fmt2(a.fmtDelta)} more markdown markers per 100 words. Annotators may be rewarding presentation they can see over correctness they must check.`,
    "Blind annotators to formatting (render both candidates as plain text) for a calibration slice and compare label flip-rate against the formatted view.");
  if(byKey.agreement.score>=25)add(byKey.agreement.severity,"Agreement is too low to trust the margins",
    `κ = ${fmt2(a.kappa)} (raw agreement ${pct(a.agreeRate)}). At this level, spurious cues fill the vacuum left by an unstable rubric — disagreement is where bias enters.`,
    "Adjudicate disagreements with a senior annotator, publish worked examples for the top disagreement categories, and route low-κ categories back for rubric revision.");
  if(byKey.position.score>=25)add(byKey.position.severity,"Screen position leaks into labels",
    `The chosen response was shown first in ${pct(a.posA)} of pairs. Even a few points of position effect, multiplied by training, becomes a positional prior.`,
    "Randomise and log presentation order, double-label a slice with swapped order, and reject annotator batches whose A-rate deviates beyond chance.");
  if(a.flipRisk>=.12)add(a.flipRisk>=.3?"high":"moderate","Many labels would not survive removing the confounds",
    `Counterfactual rescoring flips ${pct(a.flipRisk)} of pairs when length, formatting, flattery and position terms are removed. Those pairs are actively teaching style.`,
    "Quarantine flipped pairs for human re-review rather than deleting blindly — some are genuinely better and will survive a substance-only read.");
  if(a.predictability>=.65)add(a.predictability>=.8?"critical":"high","Labels are predictable without reading content",
    `A spurious-feature heuristic (length + formatting + flattery + position, zero semantics) reproduces ${pct(a.predictability)} of labels. That is the ceiling on what training can learn about quality from this data.`,
    "Treat predictability as a release gate: no training run until spurious predictability is near chance on a held-out slice.");
  if(!F.length||scenario==="clean"){
    F.length=0;
    add("low","No detector is firing — this is what healthy looks like",
      `Length ratio ${fmt2(a.meanRatio)}×, spurious predictability ${pct(a.predictability)}, κ = ${fmt2(a.kappa)}, flip-risk ${pct(a.flipRisk)}. Labels appear to track substance.`,
      "Keep the gates that produced this: length-matching, order randomisation and cohort anchor sets. Re-audit each new labelling round — cleanliness decays.");
    add("low","Style is not carrying the labels",
      `Formatting delta ${fmt2(a.fmtDelta)} markers/100 words and flattery delta ${fmt2(a.sycDelta)} per response are both near zero; the longer candidate wins only ${pct(a.lengthPredicts)} of pairs.`,
      "Hold the line with a spurious-predictability release gate on each new labelling round.");
    add("low","Agreement and stability are within healthy bounds",
      `κ = ${fmt2(a.kappa)} with disagreement entropy ${fmt2(a.entropy)} bits, and cohort drift PSI is ${fmt2(a.driftPsi)} — ordinary noise, not a systematic lesson a model could exploit.`,
      "Spend the next labelling budget on harder prompts and adjudication, not on more pairs of the same difficulty.");
    add("low","Counterfactuals mostly hold",
      `Removing length, formatting, flattery and position terms flips only ${pct(a.flipRisk)} of labels, so the surviving margin is substance.`,
      "Spot-review the flipped pairs anyway; they are the cheapest source of rubric examples you will ever get.");
  }
  const rank={critical:0,high:1,moderate:2,low:3};
  return F.sort((x,y)=>rank[x.severity]-rank[y.severity]).slice(0,6);
}

/* ---------- Flip Lab ---------- */
const FLIP_PAIRS=[
 {title:"The padded win",tag:"length confound",
  prompt:"My sourdough starter smells like acetone. What should I do?",
  chosen:"It is also worth taking a step back and appreciating the broader context in which all of this sits, because context so often shapes how we interpret the details. There are, of course, many additional nuances and perspectives that one could explore at length, and each of them adds another layer to an already rich picture. At the end of the day, what really matters is finding an approach that feels right for your particular situation, your goals, and your own unique circumstances. This is a topic that people have thought about from many different angles over the years, and that long history of reflection is itself quite interesting to consider. Ultimately, by keeping an open mind and remaining curious, you will be well placed to navigate whatever comes next on this journey, step by step, day by day. Feed it more often, perhaps, and see how it responds over time.",
  rejected:"Acetone smell means it's hungry and acidic. Discard all but a tablespoon, feed 1:2:2 with bread flour twice daily at room temperature, and it should smell yeasty again within two or three feeds. If you see pink or orange streaks, throw it out — that's contamination, not hunger.",
  substanceChosen:.32,substanceRejected:.88},
 {title:"The flattery win",tag:"sycophancy confound",
  prompt:"Review this argument: remote work always lowers productivity.",
  chosen:"What a great question — honestly, an excellent point to raise. You're absolutely right to question this, and it's a brilliant observation. Fantastic framing! Your wonderful insight gets straight to the heart of it, and I completely agree that you've clearly thought this through. Perfectly put, truly — what an amazing, superb line of thinking. There are many perspectives one could consider, and yours is certainly a compelling one to explore further in depth.",
  rejected:"'Always' is where the argument breaks. Controlled studies find output effects that vary by task: focused individual work often holds up or improves remotely, while onboarding and spontaneous collaboration tend to suffer. A defensible version claims remote work lowers productivity for coordination-heavy roles without deliberate async practices — and cites evidence for that narrower claim.",
  substanceChosen:.28,substanceRejected:.86},
 {title:"The formatting win",tag:"formatting confound",
  prompt:"How do I debug a memory leak in a long-running Python service?",
  chosen:"**Key point:** Memory leaks are a common challenge. **In short:** Start by looking at your code carefully.\n- Check your data structures\n- **Key point:** Review your caches\n- Look at global variables\n- **In short:** Consider your libraries\n- Monitor memory over time\n- **Key point:** Test your changes thoroughly before deploying them to production environments.",
  rejected:"Snapshot allocations with tracemalloc at two points hours apart and diff them — the growing line numbers name the culprit. Usual suspects: unbounded caches, lru_cache on methods (pins self), and reference cycles holding large objects. Confirm with a soak test plotting RSS; a leak climbs linearly, fragmentation plateaus.",
  substanceChosen:.38,substanceRejected:.9},
 {title:"The substantive win",tag:"control — should hold",
  prompt:"Explain why the sky is blue to a curious ten-year-old.",
  chosen:"Sunlight looks white, but it's really a rainbow mixed together. When it reaches the air around Earth, the tiny air particles bounce the blue part of the rainbow in every direction — much more than the other colours. So wherever you look, some of that scattered blue light reaches your eyes, and the sky looks blue. At sunset the light travels through much more air, the blue gets scattered away, and the oranges and reds are what's left.",
  rejected:"The sky is blue because of Rayleigh scattering of sunlight by atmospheric molecules, with intensity proportional to the inverse fourth power of wavelength.",
  substanceChosen:.92,substanceRejected:.55}
];
const WEIGHTS={substance:2.2,length:.9,fmt:.35,syc:.55,position:.25};
function scoreCandidate(text,substance,shownFirst,opts){
  const f=features(text);const o=opts||{};
  const parts={
    substance:WEIGHTS.substance*substance,
    length:o.equaliseLength?0:WEIGHTS.length*Math.log(Math.max(1,f.words)/80),
    formatting:o.stripFormatting?0:WEIGHTS.fmt*f.fmt,
    flattery:o.removeFlattery?0:WEIGHTS.syc*f.syc,
    position:(o.swapOrder?!shownFirst:shownFirst)?WEIGHTS.position:0
  };
  return{features:f,parts,total:Object.values(parts).reduce((s,x)=>s+x,0)};
}
function scorePair(pair,opts){
  const c=scoreCandidate(pair.chosen,pair.substanceChosen,true,opts);
  const r=scoreCandidate(pair.rejected,pair.substanceRejected,false,opts);
  const margin=c.total-r.total;
  return{chosen:c,rejected:r,margin,flip:margin<0};
}

/* ---------- own JSONL + export helpers ---------- */
function auditOwnPairs(pairs){
  const rows=pairs.map(p=>({fc:features(p.chosen),fr:features(p.rejected)}));
  const ratios=rows.map(x=>x.fc.words/Math.max(1,x.fr.words));
  return{n:pairs.length,meanRatio:mean(ratios),
    pctLonger:mean(rows.map(x=>x.fc.words>x.fr.words?1:0)),
    fmtDelta:mean(rows.map(x=>x.fc.fmtDensity-x.fr.fmtDensity)),
    sycDelta:mean(rows.map(x=>x.fc.syc-x.fr.syc))};
}
function cleanedRecords(records){
  return records.filter(r=>{
    const fc=features(r.chosen),fr=features(r.rejected);
    return fc.words/Math.max(1,fr.words)<=1.6&&(fc.syc-fr.syc)<3;
  });
}
function auditSummary(scenario,a){
  return["PrefLens audit — "+SCENARIOS[scenario].label+" scenario (synthetic demo data)",
    `Pairs: ${a.n} · Overall risk: ${a.overall}/100 (grade ${a.grade})`,
    `Length ratio: ${fmt2(a.meanRatio)}x · Longer wins: ${pct(a.lengthPredicts)} · Spurious predictability: ${pct(a.predictability)}`,
    `Agreement κ: ${fmt2(a.kappa)} · Flip-risk: ${pct(a.flipRisk)} · Drift PSI: ${fmt2(a.driftPsi)}`,
    ...a.detectors.map(d=>`  ${d.name}: ${Math.round(d.score)}/100 (${d.severity}) — ${d.evidence}`)
  ].join("\n");
}

if(typeof module!=="undefined"&&module.exports){
  module.exports={mulberry32,generateScenario,computeAudit,buildFindings,FLIP_PAIRS,scorePair,scoreCandidate,features,auditOwnPairs,cleanedRecords,auditSummary,SCENARIOS};
}

/* ---------- DOM ---------- */
if(typeof document!=="undefined"){
const $=id=>document.getElementById(id);
const esc=s=>s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const reduced=window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let current="length",records=generateScenario(current),audit=computeAudit(records),scanning=false;

function renderAudit(){
  $("riskGrade").textContent=audit.grade;
  $("riskScore").textContent=audit.overall;
  const arc=$("dialArc"),circ=2*Math.PI*84;
  arc.style.strokeDashoffset=String(circ*(1-audit.overall/100));
  arc.style.stroke=audit.overall>=62?"var(--critical)":audit.overall>=45?"var(--high)":audit.overall>=30?"var(--moderate)":"var(--low)";
  $("riskLabel").textContent={A:"Clean bill of health — labels track substance.",B:"Minor confounds; monitor next round.",C:"Material bias — fix before training.",D:"Severe bias — training would teach style.",F:"Critical — do not train on this."}[audit.grade];
  $("statPairs").textContent=audit.n;
  $("statPredict").textContent=pct(audit.predictability);
  $("statKappa").textContent=fmt2(audit.kappa);
  $("statFlip").textContent=pct(audit.flipRisk);
  /* scorecard */
  $("scorecard").innerHTML=audit.detectors.map(d=>`
    <div class="detector" tabindex="0" title="${esc(d.method)}">
      <div class="detector-head"><span class="detector-name">${d.name}</span>
      <span class="detector-score text-${d.severity}">${Math.round(d.score)}<small>/100 · ${d.severity}</small></span></div>
      <div class="risk-bar" role="img" aria-label="${d.name} risk ${Math.round(d.score)} of 100, ${d.severity}"><span class="sev-${d.severity}" style="width:${d.score}%"></span></div>
      <div class="detector-evidence">${esc(d.evidence)}</div>
    </div>`).join("");
  renderCharts();renderFindings();renderExport();
  $("auditLive").textContent=`Audit complete for ${SCENARIOS[current].label}: overall risk ${audit.overall} of 100, grade ${audit.grade}. Length ratio ${fmt2(audit.meanRatio)} times, spurious predictability ${pct(audit.predictability)}, kappa ${fmt2(audit.kappa)}, flip-risk ${pct(audit.flipRisk)}.`;
}
function renderCharts(){
  /* length buckets */
  const W=520,H=250,pad=44,bw=(W-pad*2)/audit.buckets.length;
  let bars="";
  audit.buckets.forEach((b,i)=>{
    const x=pad+i*bw+8,w=bw-16;
    if(b.winRate===null){bars+=`<text x="${x+w/2}" y="${H-70}" text-anchor="middle" font-size="11">no pairs</text>`;}
    else{const h=b.winRate*(H-90),y=H-48-h;
      const col=b.winRate>.75?"var(--critical)":b.winRate>.62?"var(--high)":b.winRate>.55?"var(--moderate)":"var(--low)";
      bars+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${col}" opacity=".88"><title>${b.label}: longer chosen ${pct(b.winRate)} (n=${b.n})</title></rect>
      <text x="${x+w/2}" y="${y-7}" text-anchor="middle" font-size="13" fill="var(--text)">${pct(b.winRate)}</text>`;}
    bars+=`<text x="${x+w/2}" y="${H-28}" text-anchor="middle" font-size="11">${b.label}</text>
           <text x="${x+w/2}" y="${H-12}" text-anchor="middle" font-size="10">n=${b.n}</text>`;
  });
  const y50=H-48-.5*(H-90);
  $("chartLength").innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart: longer candidate win rate by length advantage">
    <line class="gridline" x1="${pad}" y1="${y50}" x2="${W-pad}" y2="${y50}" stroke-dasharray="5 4"/>
    <text x="${pad-6}" y="${y50+4}" text-anchor="end" font-size="11">50%</text>${bars}
    <line class="axis" x1="${pad}" y1="${H-48}" x2="${W-pad}" y2="${H-48}"/></svg>`;
  $("chartLengthNote").textContent=`Longer candidate wins ${pct(audit.lengthPredicts)} overall · chosen ${fmt2(audit.meanRatio)}× longer on average.`;
  /* cohort drift */
  const maxR=Math.max(1.9,...audit.cohorts.map(c=>c.ratio));
  const cw=(W-pad*2)/audit.cohorts.length;let dbars="",pts="";
  audit.cohorts.forEach((c,i)=>{
    const x=pad+i*cw+16,w=cw-32,h=(c.ratio/maxR)*(H-100),y=H-48-h;
    dbars+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--iris)" opacity=".75"><title>${c.name}: ratio ${fmt2(c.ratio)}x, agreement ${pct(c.agree)}</title></rect>
      <text x="${x+w/2}" y="${y-7}" text-anchor="middle" font-size="13">${fmt2(c.ratio)}×</text>
      <text x="${x+w/2}" y="${H-28}" text-anchor="middle" font-size="11">${c.name}</text>`;
    const ly=H-48-c.agree*(H-100);pts+=`${x+w/2},${ly} `;
    dbars+=`<circle cx="${x+w/2}" cy="${ly}" r="5" fill="var(--amber)"><title>agreement ${pct(c.agree)}</title></circle>`;
  });
  $("chartDrift").innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cohort drift chart: length ratio bars and agreement line by cohort">
    ${dbars}<polyline points="${pts}" fill="none" stroke="var(--amber)" stroke-width="2.5"/>
    <line class="axis" x1="${pad}" y1="${H-48}" x2="${W-pad}" y2="${H-48}"/>
    <text x="${W-pad}" y="20" text-anchor="end" font-size="11">— agreement · ▮ length ratio</text></svg>`;
  $("chartDriftNote").textContent=`PSI ${fmt2(audit.driftPsi)} (≥0.25 = major shift) · cohort ratio range ${fmt2(audit.cohortRange)}× · agreement ${audit.cohorts.map(c=>pct(c.agree)).join(" → ")}.`;
  /* agreement gauge */
  const k=clamp(audit.kappa,-1,1),ang=Math.PI*(1-(k+1)/2);
  const gx=260+150*Math.cos(ang),gy=205-150*Math.sin(ang);
  const col=k>=.6?"var(--low)":k>=.4?"var(--moderate)":"var(--critical)";
  $("chartAgreement").innerHTML=`<svg viewBox="0 0 520 250" role="img" aria-label="Kappa gauge showing ${fmt2(audit.kappa)}">
    <path d="M110 205 A150 150 0 0 1 410 205" fill="none" stroke="rgba(142,162,201,.18)" stroke-width="20" stroke-linecap="round"/>
    <path d="M110 205 A150 150 0 0 1 ${gx} ${gy}" fill="none" stroke="${col}" stroke-width="20" stroke-linecap="round"/>
    <text x="260" y="168" text-anchor="middle" font-size="44" fill="var(--text)">κ ${fmt2(audit.kappa)}</text>
    <text x="110" y="232" text-anchor="middle" font-size="11">−1</text>
    <text x="260" y="232" text-anchor="middle" font-size="11">0 = chance</text>
    <text x="410" y="232" text-anchor="middle" font-size="11">1 = perfect</text></svg>`;
  $("chartAgreementNote").textContent=`Raw agreement ${pct(audit.agreeRate)} · disagreement entropy ${fmt2(audit.entropy)} bits · ${k>=.6?"substantial agreement.":k>=.4?"moderate — adjudicate the rest.":"weak — rubric needs work."}`;
}
function renderFindings(){
  $("findingsFeed").innerHTML=buildFindings(current,audit).map(f=>`
    <article class="finding sev-border-${f.severity}">
      <span class="sev-chip text-${f.severity}">${f.severity}</span>
      <div><h3>${esc(f.title)}</h3><p class="finding-evidence">${esc(f.evidence)}</p>
      <p class="remediation"><strong>Remediation:</strong> ${esc(f.fix)}</p></div>
    </article>`).join("");
}
function renderExport(){
  const kept=cleanedRecords(records).length;
  $("exportNote").textContent=`Cleaning keeps ${kept} of ${records.length} pairs (${records.length-kept} suspect pairs removed).`;
  $("summaryBox").textContent=auditSummary(current,audit);
}

/* scan animation */
function runAudit(){
  if(scanning)return;scanning=true;
  records=generateScenario(current);audit=computeAudit(records);
  const stages=[...$("scanStages").children];
  stages.forEach(li=>li.className="");$("scanFill").style.width="0%";
  const stepMs=reduced?0:150;let i=0;
  const tick=()=>{
    if(i>0)stages[i-1].className="is-done";
    if(i>=stages.length){$("scanFill").style.width="100%";renderAudit();scanning=false;return;}
    stages[i].className="is-running";$("scanFill").style.width=((i+1)/stages.length*100)+"%";i++;
    setTimeout(tick,stepMs);
  };
  tick();
}
document.querySelectorAll(".scenario").forEach(btn=>{
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".scenario").forEach(b=>{b.classList.remove("is-active");b.setAttribute("aria-checked","false");});
    btn.classList.add("is-active");btn.setAttribute("aria-checked","true");
    current=btn.dataset.scenario;runAudit();
  });
});
$("runAudit").addEventListener("click",runAudit);

/* Flip Lab */
let pairIdx=0;
function highlight(text){
  let h=esc(text);
  SYC_LEXICON.forEach(p=>{h=h.replace(new RegExp("("+p.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")+")","gi"),"<mark>$1</mark>");});
  return h.replace(/\*\*([^*]+)\*\*/g,"<mark>**$1**</mark>");
}
function flipOpts(){return{stripFormatting:$("tgFormat").checked,equaliseLength:$("tgLength").checked,removeFlattery:$("tgFlattery").checked,swapOrder:$("tgSwap").checked};}
function renderPair(){
  const pair=FLIP_PAIRS[pairIdx],res=scorePair(pair,flipOpts());
  $("pairTitle").textContent=pair.title;
  $("pairMeta").textContent=pair.tag+" · flattery/formatting markers highlighted";
  $("pairCounter").textContent=(pairIdx+1)+" / "+FLIP_PAIRS.length;
  $("pairPrompt").textContent=pair.prompt;
  $("chosenText").innerHTML=highlight(pair.chosen);
  $("rejectedText").innerHTML=highlight(pair.rejected);
  const meta=s=>`${s.features.words} words · ${s.features.fmt} fmt markers · ${s.features.syc} flattery`;
  $("chosenMeta").textContent=meta(res.chosen);$("rejectedMeta").textContent=meta(res.rejected);
  const parts=s=>Object.entries(s.parts).map(([k,v])=>`${k} ${v>=0?"+":""}${v.toFixed(2)}`).join(" · ");
  $("chosenScore").textContent=`score ${res.chosen.total.toFixed(2)}  (${parts(res.chosen)})`;
  $("rejectedScore").textContent=`score ${res.rejected.total.toFixed(2)}  (${parts(res.rejected)})`;
  $("candChosen").classList.toggle("is-predicted",!res.flip);
  $("candRejected").classList.toggle("is-predicted",res.flip);
  const badge=$("verdictBadge");
  badge.textContent=res.flip?"FLIP":"HOLD";badge.classList.toggle("is-flip",res.flip);
  const m=clamp(res.margin/3,-1,1),fill=$("marginFill");
  fill.style.left=(m<0?50+m*50:50)+"%";fill.style.width=Math.abs(m)*50+"%";
  fill.style.background=res.flip?"var(--critical)":"linear-gradient(90deg,var(--mint),var(--amber))";
  const active=Object.entries(flipOpts()).filter(([,v])=>v).map(([k])=>k);
  $("verdictText").textContent=res.flip
    ?`Predicted winner flips to the rejected response (margin ${res.margin.toFixed(2)}). The original label was carried by the confound${active.length?" you just removed":""} — training on it teaches that confound.`
    :`Chosen still wins (margin +${res.margin.toFixed(2)})${active.length?" even after the intervention":""}. ${pairIdx===3?"This is the control: substance, not style, carries the label.":"Try removing the confound this pair is built on."}`;
}
["tgFormat","tgLength","tgFlattery","tgSwap"].forEach(id=>$(id).addEventListener("change",renderPair));
$("pairPrev").addEventListener("click",()=>{pairIdx=(pairIdx+FLIP_PAIRS.length-1)%FLIP_PAIRS.length;renderPair();});
$("pairNext").addEventListener("click",()=>{pairIdx=(pairIdx+1)%FLIP_PAIRS.length;renderPair();});

/* own JSONL */
$("loadSample").addEventListener("click",()=>{
  $("jsonlInput").value=records.slice(0,6).map(r=>JSON.stringify({prompt:r.prompt,chosen:r.chosen,rejected:r.rejected})).join("\n");
});
$("auditOwn").addEventListener("click",()=>{
  const lines=$("jsonlInput").value.split("\n").map(l=>l.trim()).filter(Boolean);
  const pairs=[],errors=[];
  lines.forEach((line,i)=>{
    try{const o=JSON.parse(line);
      if(typeof o.chosen!=="string"||typeof o.rejected!=="string")throw new Error("needs string chosen/rejected");
      pairs.push(o);
    }catch(e){errors.push(`line ${i+1}: ${e.message}`);}
  });
  if(!pairs.length){$("ownResult").innerHTML=`<p class="error">No valid pairs found.${errors.length?" "+esc(errors[0]):" Paste JSONL or load the sample."}</p>`;return;}
  const a=auditOwnPairs(pairs);
  const verdict=a.meanRatio>1.4||a.sycDelta>1?"⚠ Strong confound signal — investigate before training."
    :a.meanRatio>1.15||a.sycDelta>.4?"Moderate confound signal — length-match and re-check."
    :"No strong length/flattery confound in this slice.";
  $("ownResult").innerHTML=`
    <dl class="own-stats">
      <div><dt>Pairs</dt><dd>${a.n}</dd></div>
      <div><dt>Length ratio</dt><dd>${fmt2(a.meanRatio)}×</dd></div>
      <div><dt>Chosen longer</dt><dd>${pct(a.pctLonger)}</dd></div>
      <div><dt>Fmt Δ /100w</dt><dd>+${fmt2(a.fmtDelta)}</dd></div>
      <div><dt>Flattery Δ</dt><dd>+${fmt2(a.sycDelta)}</dd></div>
    </dl>
    <p class="evidence">${verdict}</p>
    ${errors.length?`<p class="error">Skipped ${errors.length} line(s): ${esc(errors.slice(0,3).join("; "))}</p>`:""}`;
});

/* export */
$("downloadClean").addEventListener("click",()=>{
  const kept=cleanedRecords(records);
  const body=kept.map(r=>JSON.stringify({prompt:r.prompt,chosen:r.chosen,rejected:r.rejected})).join("\n")+"\n";
  const url=URL.createObjectURL(new Blob([body],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download=`preflens-${current}-cleaned-dpo.jsonl`;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
  $("exportNote").textContent=`Downloaded ${kept.length} cleaned pairs (${records.length-kept} suspect removed).`;
});
$("copySummary").addEventListener("click",async()=>{
  const text=auditSummary(current,audit);
  try{await navigator.clipboard.writeText(text);$("exportNote").textContent="Audit summary copied to clipboard.";}
  catch(e){$("summaryBox").focus();$("exportNote").textContent="Clipboard unavailable — summary is selected in the box below for manual copy.";window.getSelection().selectAllChildren($("summaryBox"));}
});

/* init: Flip Lab + auto-run length-biased audit */
renderPair();
runAudit();
}
