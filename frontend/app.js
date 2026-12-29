"use strict";
const $=id=>document.getElementById(id);
const pages={overview:"Overview",review:"New review",verdict:"Claim verdict",evidence:"Policy evidence",actions:"Action plan",message:"Insurer message",help:"Help & privacy"};
let current="overview", mode="text", file=null, policyMode="auto", policyFile=null, pending=false, report=null, lastCompleted="", requestId="", checked=new Set();
const embedded=window.parent!==window;
const send=(type,extra={})=>{if(embedded)window.parent.postMessage({isStreamlitMessage:true,type,...extra},"*")};
function size(){send("streamlit:setFrameHeight",{height:Math.ceil(document.querySelector(".shell").getBoundingClientRect().height)+2})}
function navigate(page){if(!pages[page])page="overview";location.hash=page;show(page)}
function show(page){current=pages[page]?page:"overview";document.querySelectorAll(".page").forEach(e=>e.hidden=e.id!==current);document.querySelectorAll("[data-nav]").forEach(e=>{const active=e.dataset.nav===current;e.classList.toggle("active",active);if(active)e.setAttribute("aria-current","page");else e.removeAttribute("aria-current")});$("current-page").textContent=pages[current];requestAnimationFrame(size)}
window.addEventListener("hashchange",()=>show(location.hash.slice(1)));
function setMode(value){mode=value;$("text-input").hidden=mode!=="text";$("pdf-input").hidden=mode!=="pdf";for(const m of ["text","pdf"]){$("mode-"+m).classList.toggle("selected",m===mode);$("mode-"+m).setAttribute("aria-pressed",String(m===mode))}valid()}
function updateCount(){$("count").textContent=$("letter").value.length.toLocaleString()+" / 25,000";valid()}
function policyReady(){if(policyMode==="upload")return !!policyFile;if(policyMode==="link"){try{return new URL($("policy-url").value.trim()).protocol==="https:"}catch{return false}}return true}
function valid(){$("submit").disabled=pending||!$("confirm").checked||!policyReady()||(mode==="text"?$("letter").value.trim().length<50:!file);$("loading").hidden=!pending;$("submit").textContent=pending?"Reviewing…":"Review my claim →"}
function error(message){$("error").hidden=!message;$("error").textContent=message||"";size()}
function selectFile(f){if(!f)return;if(!f.name.toLowerCase().endsWith(".pdf")||f.size>10000000){file=null;$("file").value="";$("filename").textContent="Choose a PDF or drop it here";$("removefile").hidden=true;error("Choose a PDF under 10 MB.");valid();return}file=f;$("filename").textContent=f.name;$("removefile").hidden=false;error("");valid()}
$("mode-text").onclick=()=>setMode("text");$("mode-pdf").onclick=()=>setMode("pdf");$("letter").oninput=updateCount;$("confirm").onchange=valid;$("file").onchange=e=>selectFile(e.target.files[0]);
$("removefile").onclick=()=>{file=null;$("file").value="";$("filename").textContent="Choose a PDF or drop it here";$("removefile").hidden=true;valid()};
const drop=$("dropzone");drop.addEventListener("dragover",e=>{e.preventDefault();drop.classList.add("dragging")});drop.addEventListener("dragleave",()=>drop.classList.remove("dragging"));drop.addEventListener("drop",e=>{e.preventDefault();drop.classList.remove("dragging");selectFile(e.dataTransfer.files[0])});
$("sample").onclick=()=>{$("letter").value="This is a fictional test letter. The health plan is HDFC ERGO Optima Secure. My policy began on 1 January 2020 and has been renewed continuously with the same sum insured. My claim for a February 2026 hospitalisation was denied because of alleged non-disclosure of a condition before purchase. The policy version and UIN are not stated.";updateCount()};
function setPolicyMode(value){policyMode=["auto","link","upload"].includes(value)?value:"auto";document.querySelectorAll('input[name="policy-source"]').forEach(el=>{el.checked=el.value===policyMode;el.closest(".source-option").classList.toggle("chosen",el.checked)});$("policy-link-input").hidden=policyMode!=="link";$("policy-upload-input").hidden=policyMode!=="upload";valid();size()}
function clearPolicyFile(){policyFile=null;$("policy-file").value="";$("policy-filename").textContent="Up to 15 MB · 180 pages · text-based PDF only.";$("policy-remove").hidden=true;valid()}
document.querySelectorAll('input[name="policy-source"]').forEach(el=>el.onchange=()=>setPolicyMode(el.value));
$("policy-url").oninput=valid;
$("policy-file").onchange=e=>{const f=e.target.files[0];if(!f){clearPolicyFile();return}if(!f.name.toLowerCase().endsWith(".pdf")||f.size>15000000){clearPolicyFile();error("Choose a public policy wording PDF under 15 MB.");return}policyFile=f;$("policy-filename").textContent=f.name+" · ready to review";$("policy-remove").hidden=false;error("");valid()};
$("policy-remove").onclick=clearPolicyFile;
function readBase64(f){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",")[1]);reader.onerror=reject;reader.readAsDataURL(f)})}
function retryPolicy(method,url=""){if(pending)return;if(url)$("policy-url").value=url;setPolicyMode(method);error("");navigate("review");requestAnimationFrame(()=>document.querySelector(".policy-source").scrollIntoView({block:"nearest"}))}
$("retry-upload").onclick=()=>retryPolicy("upload");
$("retry-link").onclick=()=>retryPolicy("link");
function id(){return (globalThis.crypto?.randomUUID?.()||Date.now()+"-"+Math.random().toString(36).slice(2))}
$("submit").onclick=async()=>{if(!embedded){error("Open this frontend using the Python application to run live reviews.");return}if($("submit").disabled)return;pending=true;valid();error("");requestId=id();const payload={action:"review",id:requestId,mode,policy_mode:policyMode,confirmed:$("confirm").checked};const selectedPolicyFile=policyFile;const selectedPolicyUrl=$("policy-url").value.trim();try{if(mode==="pdf"){payload.pdf=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",")[1]);reader.onerror=reject;reader.readAsDataURL(file)})}else payload.text=$("letter").value;if(payload.policy_mode==="link")payload.policy_url=selectedPolicyUrl;if(payload.policy_mode==="upload"){payload.policy_pdf=await readBase64(selectedPolicyFile);payload.policy_filename=selectedPolicyFile.name}send("streamlit:setComponentValue",{value:payload,dataType:"json"})}catch{pending=false;valid();error("Could not prepare the document. Try again.")}};
$("new-review").onclick=()=>{if(pending){navigate("review");return}report=null;checked.clear();$("letter").value="";$("removefile").click();$("confirm").checked=false;clearPolicyFile();$("policy-url").value="";setPolicyMode("auto");error("");setMode("text");updateCount();renderReport();navigate("review");if(embedded)send("streamlit:setComponentValue",{value:{action:"clear",id:id()},dataType:"json"})};
function node(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=String(text);return e}
function empty(el){el.replaceChildren(node("div","featureicon green","◎"),node("h2","","Your assessment will appear here"),node("p","","Submit a rejection letter to unlock this part of the review."));let a=node("a","button primary","Start a claim review →");a.href="#review";el.append(a)}
for(const p of ["verdict","evidence","actions","message"])empty($(p+"-empty"));
function verdictLabel(v){if(report?.review_status==="policy_unverified")return "Policy verification pending";if(report?.review_status==="missing_claim_facts")return "More claim details needed";if(report?.review_status==="more_evidence_needed")return "More evidence needed";if(report?.review_status==="indexed_provisional")return v==="Insufficient information"?"Provisional review — details needed":"Provisional: "+(v==="Likely justified"?"rejection likely justified":"rejection likely challengeable");return v==="Likely justified"?"Rejection likely justified":v==="Likely challengeable"?"Rejection likely challengeable":v||"Insufficient information"}
function renderReport(){const has=!!report;document.body.classList.toggle("has-report",has);document.querySelectorAll(".reportonly").forEach(e=>e.hidden=!has);document.querySelectorAll(".empty").forEach(e=>e.hidden=has);if(!has){size();return}let verdict=String(report.verdict||"Insufficient information");$("verdict-title").textContent=verdictLabel(verdict);$("verdictbox").className="verdictbox"+(report.review_status==="indexed_provisional"?" caution":verdict==="Likely challengeable"?"":verdict==="Likely justified"?" denied":" caution");$("explanation").textContent=report.explanation||"";$("message-text").textContent=report.appeal_message||"No message was produced.";renderIssues();
const ev=$("evidence-list");ev.replaceChildren();
const sources=Array.isArray(report.evidence)?report.evidence:[];
const candidates=Array.isArray(report.candidate_evidence)?report.candidate_evidence:[];
if(!sources.length){
 const card=node("div","panel resultpanel evidence-wide");
 card.append(node("h2","",candidates.length?"Policy passages found — review needed":"No policy passages available"),
 node("p","",candidates.length?"The following exact excerpts were retrieved, but they have not been established as supporting a verdict. Confirm the applicable wording before relying on them.":"No readable matching passages were retrieved. Open the candidate documents below or provide the policy PDF."));
 ev.append(card);
}
if(candidates.length)ev.append(node("h2","support-title evidence-wide","Potentially relevant policy quotations"));
for(const [item,candidate] of [...sources.map(e=>[e,false]),...candidates.map(e=>[e,true])]){
 const card=node("article","panel"+(candidate?" candidate-quote":""));
 const head=node("div","source-head");
 head.append(node("h3","",item.clause&&item.clause!=="Not identified"?"Clause "+item.clause:"Policy excerpt"),
 node("span","tag",item.source_kind==="indexed"?"Indexed text · no PDF page":"PDF p. "+(item.page??"—")));
 card.append(head,node("blockquote","quote",item.quote||""));
 if(candidate)card.append(node("p","notice","Candidate passage — relevance and applicable policy version still need confirmation."));
 if(item.source_kind==="indexed")card.append(node("p","notice","Text retrieved from the official URL via an extraction service; original PDF not independently verified."));
 if(item.source_kind==="uploaded")card.append(node("p","notice","User-supplied PDF: "+(item.source_label||"Public policy wording")+" — authenticity not independently verified."));
 try{const source=new URL(item.source);if(source.protocol==="https:"){const a=node("a","button ghost small","Open official document ↗");a.href=source.href;a.target="_blank";a.rel="noopener noreferrer";card.append(a)}}catch{}
 ev.append(card);
}
renderSupportingDocuments(sources);renderActions();size()}
function renderIssues(){
 const region=$("issue-assessments");region.replaceChildren();const issues=Array.isArray(report?.issues)?report.issues:[];region.hidden=!issues.length;
 if(!issues.length)return;
 region.append(node("h2","support-title evidence-wide","Rejection grounds"));
 for(const issue of issues){
   const card=node("article","panel issue-card");const head=node("div","source-head");
   const status=issue.status||"Needs verification";head.append(node("h3","",issue.ground||"Rejection ground"),node("span","tag issue-status "+(status==="Likely challengeable"?"issue-green":status==="Likely justified"?"issue-red":"issue-amber"),status==="Needs verification"?status:"Preliminary: "+status));
   card.append(head,node("div","prose",issue.explanation||""));
   if((issue.evidence_ids||[]).length){const a=node("a","button ghost small","View cited policy evidence");a.href="#evidence";card.append(a)}
   region.append(card);
 }
}
function renderSupportingDocuments(evidence){const list=$("supporting-documents");list.replaceChildren();const docs=Array.isArray(report?.supporting_documents)?report.supporting_documents:[];if(docs.length){const title=node("h2","support-title","Supporting documents");list.append(title);for(const item of docs){const card=node("article","panel support-document");card.append(node("h3","",item.type||"Supporting policy document"));if(item.source_kind==="uploaded"){card.append(node("p","notice",item.label||"Uploaded public wording PDF"));list.append(card);continue}try{const u=new URL(item.url);if(u.protocol!=="https:")continue;card.append(node("p","notice",u.hostname+" · "+(decodeURIComponent(u.pathname.split("/").pop()||"Policy page"))));const actions=node("div","nextrow");const open=node("a","button ghost small","Open source ↗");open.href=u.href;open.target="_blank";open.rel="noopener noreferrer";actions.append(open);if(item.source_kind==="candidate"||item.source_kind==="indexed"){const retry=node("button","button ghost small","Use this link");retry.type="button";retry.onclick=()=>retryPolicy("link",u.href);actions.append(retry)}card.append(actions);list.append(card)}catch{}}}
$("policy-retry").hidden=!!evidence.length&&report?.review_status!=="indexed_provisional";
}
function renderActions(){const list=$("action-list");list.replaceChildren();const steps=Array.isArray(report?.next_steps)?report.next_steps:[];if(!steps.length)list.append(node("p","notice","No action plan was generated."));steps.forEach((step,i)=>{const label=node("label","actionitem");const input=node("input");input.type="checkbox";input.checked=checked.has(i);input.addEventListener("change",()=>{input.checked?checked.add(i):checked.delete(i);actionCount()});label.append(input,node("span","",step));list.append(label)});actionCount()}
function actionCount(){$("action-count").textContent=checked.size+" / "+(Array.isArray(report?.next_steps)?report.next_steps.length:0)+" complete"}
function reportText(){if(!report)return "";let lines=["CLAIMASSIST — CLAIM ASSESSMENT","",verdictLabel(report.verdict),"",report.explanation||"","","POLICY EVIDENCE"];for(const e of report.evidence||[])lines.push("", "Clause: "+e.clause,"PDF page: "+(e.page??"Not independently verified"),"Quotation: "+e.quote,"Source: "+e.source);lines.push("","INDIVIDUAL REJECTION GROUNDS");for(const issue of report.issues||[])lines.push("",issue.ground+": "+issue.status,issue.explanation);lines.push("","CANDIDATE QUOTATIONS (not verified as supporting verdict)");for(const e of report.candidate_evidence||[])lines.push("","Clause: "+e.clause,"PDF page: "+(e.page??"Not independently verified"),"Quotation: "+e.quote,"Source: "+e.source);lines.push("","SUPPORTING DOCUMENTS");for(const d of report.supporting_documents||[])lines.push((d.type||"Document")+": "+(d.url||d.label||""));lines.push("","NEXT STEPS");(report.next_steps||[]).forEach((s,i)=>lines.push((i+1)+". "+s));lines.push("","INSURER MESSAGE",report.appeal_message||"");return lines.join("\n")}
function download(name,text){const blob=new Blob([text],{type:"text/plain;charset=utf-8"});const url=URL.createObjectURL(blob);const a=node("a");a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
document.querySelectorAll("[data-download]").forEach(b=>b.onclick=()=>{if(report)download(b.dataset.download==="message"?"insurer_message.txt":"claim_assessment.txt",b.dataset.download==="message"?report.appeal_message||"":reportText())});
$("copy-message").onclick=async()=>{if(!report)return;try{await navigator.clipboard.writeText(report.appeal_message||"");toast("Message copied.")}catch{toast("Clipboard unavailable. Download the message instead.")}};
let toastTimer;function toast(message){$("toast").textContent=message;$("toast").style.display="block";clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").style.display="none",3200)}
window.addEventListener("message",event=>{if(event.source!==parent||event.data?.type!=="streamlit:render")return;const args=event.data.args||{};const completed=args.completed_id||"";const newResponse=completed&&completed!==lastCompleted;lastCompleted=completed;report=args.report||null;if(newResponse){pending=false;checked.clear();valid();error(args.error||"");if(report)navigate("verdict");else if(args.error)navigate("review")}else if(!pending&&args.error)error(args.error);renderReport();size()});
setPolicyMode("auto");setMode("text");updateCount();renderReport();show(location.hash.slice(1)||"overview");
new ResizeObserver(size).observe(document.querySelector(".shell"));
send("streamlit:componentReady",{apiVersion:1});size();
