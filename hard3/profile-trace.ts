import fs from "node:fs";
export default function (pi:any) {
 pi.on("before_provider_request", async (event:any) => {
   const file=process.env.TBENCH_PROFILE_TRACE;
   const p=event.payload;
   const expected=JSON.parse(fs.readFileSync("/logs/agent/profile-isolation.json","utf8"));
   const min=expected.provider==="hard3-dwarfstar"?0.05:0;
   if (p.min_p===undefined && min===0) p.min_p=0;
   const valid=p.model===expected.model && p.temperature===1 && p.top_p===1 &&
     p.min_p===min && p.reasoning_effort==="high" && (p.top_k??0)===0 &&
     (p.frequency_penalty??0)===0 && (p.presence_penalty??0)===0 &&
     (p.repetition_penalty??1)===1 && p.seed==null && !p.ignore_eos &&
     p.max_tokens>0 && p.max_tokens<=524288;
   fs.appendFileSync(file!,JSON.stringify({at:new Date().toISOString(),valid,model:p.model,temperature:p.temperature,top_p:p.top_p,min_p:p.min_p,reasoning_effort:p.reasoning_effort,max_tokens:p.max_tokens})+"\n",{mode:0o600});
   if(!valid){console.error("HARD-3 sampling mismatch, request blocked");process.exit(86);}
   return p;
 });
}
