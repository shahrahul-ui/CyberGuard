const API = "http://127.0.0.1:8000";
const PAGE_SIZE = 20;
const DEFAULT_PREFS = { liveEnabled:true, pollInterval:10, compact:false, accent:"blue", reduceMotion:false };
function readPrefs(){
  try {
    const stored = JSON.parse(localStorage.getItem("cyberguard_prefs") || "{}");
    if (!stored || typeof stored !== "object" || Array.isArray(stored)) return {...DEFAULT_PREFS};
    return {
      liveEnabled: typeof stored.liveEnabled === "boolean" ? stored.liveEnabled : DEFAULT_PREFS.liveEnabled,
      pollInterval: [10, 30, 60].includes(Number(stored.pollInterval)) ? Number(stored.pollInterval) : DEFAULT_PREFS.pollInterval,
      compact: typeof stored.compact === "boolean" ? stored.compact : DEFAULT_PREFS.compact,
      accent: ["blue", "cyan", "violet"].includes(stored.accent) ? stored.accent : DEFAULT_PREFS.accent,
      reduceMotion: typeof stored.reduceMotion === "boolean" ? stored.reduceMotion : DEFAULT_PREFS.reduceMotion
    };
  } catch { return {...DEFAULT_PREFS}; }
}
let preferences = readPrefs();
function applyPreferences(){
  document.body.classList.toggle("compact-ui",Boolean(preferences.compact));
  document.body.classList.toggle("reduce-motion",Boolean(preferences.reduceMotion));
  const accents={blue:["#58a6ff","#245b91"],cyan:["#31d7e8","#176d79"],violet:["#a78bfa","#6042a4"]};
  const selected=accents[preferences.accent]||accents.blue;
  document.documentElement.style.setProperty("--cyan",selected[0]);
  document.documentElement.style.setProperty("--blue",selected[0]);
  document.documentElement.style.setProperty("--accent-deep",selected[1]);
}
function syncPreferenceControls(){
  $("prefLiveEnabled").checked=preferences.liveEnabled;
  $("prefPollInterval").value=String(preferences.pollInterval);
  $("prefCompact").checked=preferences.compact;
  $("prefAccent").value=preferences.accent;
  $("prefReduceMotion").checked=preferences.reduceMotion;
}

let pageIndex = 0, totalHistory = 0, recent = [], chart1, chart2, chart3, toastTimer;
let liveTimer = null, liveActive = true, knownAlertIds = new Set(), liveInitialized = false, newAlertsThisSession = 0;
const $ = id => document.getElementById(id);
const fmt = n => Number(n || 0).toLocaleString();
const dateFmt = value => { if (!value) return "—"; const d = new Date(value); return Number.isNaN(d.getTime()) ? "—" : d.toLocaleString(); };
async function request(path, options={}) {
  const res = await fetch(API + path, { ...options, headers: { "Content-Type":"application/json", ...(options.headers||{}) } });
  let data; try { data = await res.json(); } catch { data = null; }
  if (!res.ok) { const detail=data?.detail; throw new Error(`HTTP ${res.status}: ${typeof detail==="string"?detail:JSON.stringify(detail||data||{})}`); }
  return data;
}
function notify(message) { const el=$("toast"); el.textContent=message; el.classList.add("show"); clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.classList.remove("show"),3400); }
function esc(v) { return String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function state(id, text, cls) { const el=$(id); el.textContent=text; el.className=cls||""; }
function classPill(v) { return `<span class="pill ${v==="Benign"?"benign":"attack"}">${esc(v||"Unknown")}</span>`; }
function alertPill(v) { return `<span class="pill ${v==="ALERT"?"alert":"normal"}">${esc(v||"—")}</span>`; }
function rows(items, mode="overview") {
  if (!items.length) return `<tr><td class="empty" colspan="${mode==="history"?8:(mode==="alerts"?7:6)}">No matching records found.</td></tr>`;
  return items.map(x=>{
    const id=esc(x.id), p=classPill(x.prediction), a=alertPill(x.alert_status), sev=x.severity==="HIGH"?'<span class="high-text">HIGH</span>':esc(x.severity||"—");
    const score=Number(x.infiltration_probability??0).toFixed(2)+"%", time=esc(dateFmt(x.created_at)), model=esc(x.model||x.model_name||"—");
    if(mode==="history") return `<tr><td>#${id}</td><td>${p}</td><td>${Number(x.benign_probability??0).toFixed(2)}%</td><td>${score}</td><td>${a}</td><td>${sev}</td><td>${model}</td><td>${time}</td></tr>`;
    if(mode==="alerts") return `<tr><td>#${id}</td><td>${p}</td><td>${sev}</td><td>${score}</td><td>${model}</td><td>${time}</td><td><button class="investigate-btn" data-investigate="${id}">Investigate ↗</button></td></tr>`;
    return `<tr><td>#${id}</td><td>${p}</td><td>${score}</td><td>${a}</td><td>${sev}</td><td>${time}</td></tr>`;
  }).join("");
}
function renderStats(s) {
  const total=Number(s.total_predictions||0), benign=Number(s.benign_count||0), inf=Number(s.infiltration_count||0), alerts=Number(s.alert_count||0), high=Number(s.high_severity_count||0), normal=Number(s.normal_count||0);
  $("total").textContent=fmt(total); $("benign").textContent=fmt(benign); $("infiltration").textContent=fmt(inf); $("alerts").textContent=fmt(alerts); $("high").textContent=fmt(high); $("rate").textContent=(total?inf/total*100:0).toFixed(1)+"%";
  $("navAlerts").textContent=fmt(alerts); $("monitorAlerts").textContent=fmt(alerts); $("monitorHigh").textContent=fmt(high);
  drawCharts(benign,inf,alerts,normal);
}
function drawCharts(benign, inf, alerts, normal) {
  const canvas = $("distributionChart");
  const empty = $("distributionEmpty");

  if (!canvas || !empty) {
    console.error("CyberGuard: Overview chart elements are missing.");
    return;
  }

  if (typeof Chart === "undefined") {
    empty.textContent = "Chart.js could not load";
    empty.style.display = "flex";
    return;
  }

  empty.textContent = "No prediction records yet";
  empty.style.display = benign + inf > 0 ? "none" : "flex";

  if (chart1) {
    chart1.destroy();
    chart1 = null;
  }

  const donut = {
    labels: ["Benign", "Infiltration"],
    datasets: [{
      data: [benign, inf],
      backgroundColor: ["#35d49a", "#ff687d"],
      borderWidth: 0,
      hoverOffset: 5
    }]
  };

  chart1 = new Chart(canvas, {
    type: "doughnut",
    data: donut,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "73%",
      plugins: {
        legend: { display: false }
      }
    }
  });
}

async function stats(){const r=await request("/dashboard/stats");if(!r?.success||!r.statistics)throw Error("Unexpected /dashboard/stats response");renderStats(r.statistics);return r.statistics;}
async function timedProbe(path){
  const started=performance.now();
  try{
    const data=await request(path);
    return {ok:true,data,ms:performance.now()-started};
  }catch(error){
    return {ok:false,error:error.message,ms:performance.now()-started};
  }
}
function probeDisplay(id,timeId,result){
  state(id,result.ok?"Available":"Failed",result.ok?"ok":"bad");
  $(timeId).textContent=`${result.ms.toFixed(0)} ms`;
}
async function health(){
  ["probeRoot","probeHealth","probeDb"].forEach(id=>state(id,"Checking",""));
  const [root,h,db]=await Promise.all([
    timedProbe("/"),timedProbe("/health"),timedProbe("/dashboard/stats")
  ]);
  const model=Boolean(h.ok&&h.data?.model_loaded);
  const apiOk=root.ok&&h.ok;
  const dbOk=db.ok&&Boolean(db.data?.success&&db.data?.statistics);
  probeDisplay("probeRoot","probeRootTime",root);
  probeDisplay("probeHealth","probeHealthTime",h);
  probeDisplay("probeDb","probeDbTime",db);
  state("apiHealth",root.ok?"Online":"Offline",root.ok?"ok":"bad");
  state("dbHealth",dbOk?"Inferred connected":"Unverified",dbOk?"ok":"bad");
  state("modelHealth",model?"Loaded":"Not confirmed",model?"ok":"bad");
  state("sysApi",root.ok?"Online":"Offline",root.ok?"ok":"bad");
  state("sysDb",dbOk?"Inferred connected":"Unverified",dbOk?"ok":"bad");
  state("sysModel",model?"Loaded":"Not confirmed",model?"ok":"bad");
  $("sysApiText").textContent=root.ok?"Root endpoint responded successfully.":root.error;
  $("sysDbText").textContent=dbOk?"Statistics query succeeded; PostgreSQL connectivity is inferred.":(db.error||"Statistics response was not in the expected format.");
  $("sysModelText").textContent=model?"Health endpoint reports model_loaded = true.":(h.ok?"Health endpoint did not confirm model availability.":h.error);
  $("sysApiLatency").textContent=`Root response: ${root.ms.toFixed(0)} ms`;
  $("sysDbLatency").textContent=`Statistics query: ${db.ms.toFixed(0)} ms`;
  const featureCount=h.ok?h.data?.expected_features:null;
  $("sysModelMeta").textContent=`Expected features: ${featureCount??"Not reported"}`;
  $("runtimeModel").textContent=model?"Loaded":"Not confirmed";
  $("runtimeThreshold").textContent=h.ok&&h.data?.threshold!=null?Number(h.data.threshold).toFixed(2):"Not reported";
  $("runtimeFeatures").textContent=featureCount??"Not reported";
  $("systemLast").textContent=new Date().toLocaleString();
  const allOk=apiOk&&dbOk&&model;
  $("systemOverall").textContent=allOk?"All checked services responding":"One or more checks need attention";
  $("systemOverallText").textContent=allOk?"API, database-backed query and model-loaded flag were confirmed.":"Review the individual checks below; unavailable evidence is not treated as healthy.";
  $("healthNote").textContent=dbOk
    ?"PostgreSQL status is inferred from a successful /dashboard/stats database-backed query. The API does not currently expose a direct PostgreSQL health probe."
    :"PostgreSQL connectivity could not be confirmed because the dashboard statistics query did not return a successful response.";
  $("apiStatus").textContent=apiOk?"API ONLINE":"API OFFLINE";$("apiDot").style.background=apiOk?"var(--green)":"var(--red)";$("sideDot").style.background=apiOk?"var(--green)":"var(--red)";$("sideStatus").textContent=apiOk?"Backend reachable":"Backend unavailable";$("heroStatus").textContent=apiOk?"SYSTEM OPERATIONAL":"BACKEND OFFLINE";
  return {root,h,db,allOk};
}
async function recentRows(){const r=await request("/predictions?skip=0&limit=8");recent=r.predictions||[];$("recentRows").innerHTML=rows(recent);$("monitorRows").innerHTML=rows(recent.filter(x=>x.prediction==="Infiltration"));}
async function loadHistory(){
  const q=new URLSearchParams({skip:String(pageIndex*PAGE_SIZE),limit:String(PAGE_SIZE)});
  [["historyPrediction","prediction"],["historyAlert","alert_status"],["historySeverity","severity"]].forEach(([id,key])=>{if($(id).value)q.set(key,$(id).value);});
  const r=await request("/predictions?"+q);const items=r.predictions||[];window.currentHistory=items;totalHistory=Number(r.total_records??r.total_returned??items.length);
  const search=$("historySearch").value.trim().toLowerCase();const visible=search?items.filter(x=>`${x.id} ${x.model||x.model_name||""}`.toLowerCase().includes(search)):items;
  $("historyRows").innerHTML=rows(visible,"history");$("historySummary").textContent=`Showing ${items.length?pageIndex*PAGE_SIZE+1:0}–${pageIndex*PAGE_SIZE+items.length} of ${totalHistory}${search?" (search applies to this page)":""}`;
  $("prev").disabled=pageIndex===0;$("next").disabled=(pageIndex+1)*PAGE_SIZE>=totalHistory;
}
async function loadAlerts(){
  const q=new URLSearchParams({skip:"0",limit:"100"});if($("alertFilter").value)q.set("alert_status",$("alertFilter").value);if($("alertSeverity").value)q.set("severity",$("alertSeverity").value);
  const r=await request("/predictions?"+q);let items=r.predictions||[];
  const from=$("alertFrom").value?new Date($("alertFrom").value+"T00:00:00"):null,to=$("alertTo").value?new Date($("alertTo").value+"T23:59:59"):null;
  items=items.filter(x=>{const d=new Date(x.created_at);return(!from||d>=from)&&(!to||d<=to);});
  window.currentAlerts=items;
  $("alertRows").innerHTML=rows(items,"alerts");$("alertSummary").textContent=`${items.length} records in the latest API page match the selected filters`;
}

async function checkLiveAlerts({initial=false}={}){
  if(!liveActive)return;
  try{
    const r=await request("/predictions?skip=0&limit=20&alert_status=ALERT");
    const items=r.predictions||[];
    const currentIds=new Set(items.map(x=>String(x.id)));
    const newlySeen=liveInitialized?items.filter(x=>!knownAlertIds.has(String(x.id))):[];
    knownAlertIds=currentIds;
    liveInitialized=true;
    const feed=$("liveAlertFeed");
    if(!items.length){feed.innerHTML='<div class="empty">No alert records found. Monitoring is active.</div>';}
    else{
      feed.innerHTML=items.slice(0,8).map(x=>{
        const isNew=newlySeen.some(n=>String(n.id)===String(x.id));
        return `<div class="live-alert"><span class="live-alert-icon">⚑</span><div><strong>Alert #${esc(x.id)} · ${esc(x.prediction||"Infiltration")}</strong><small>${esc(x.severity||"Unspecified severity")} · ${esc(dateFmt(x.created_at))}</small></div><span class="live-score">${Number(x.infiltration_probability??0).toFixed(2)}%</span>${isNew?'<span class="new-badge">NEW</span>':'<span></span>'}</div>`;
      }).join("");
    }
    if(newlySeen.length){
      newAlertsThisSession+=newlySeen.length;
      $("newAlertCount").textContent=fmt(newAlertsThisSession);
      notify(`${newlySeen.length} new security alert${newlySeen.length===1?"":"s"} recorded. Latest: #${newlySeen[0].id}.`);
      // Refresh alert totals and the alert history view when it is currently open.
      stats().catch(()=>{});
      if($("page-alerts").classList.contains("active"))loadAlerts().catch(()=>{});
    }
    $("alertLastCheck").textContent=new Date().toLocaleTimeString();
    $("liveState").textContent="MONITORING";$("liveIndicator").classList.remove("paused");
  }catch(error){
    $("alertLastCheck").textContent="Check failed · "+new Date().toLocaleTimeString();
    $("liveState").textContent="API UNAVAILABLE";
    notify("Live alert check failed: "+error.message);
  }
}
function startLiveMonitoring(){
  if(liveTimer)clearInterval(liveTimer);
  if(!preferences.liveEnabled){pauseLiveMonitoring();return;}
  liveActive=true;$("toggleLive").textContent="Pause monitoring";
  $("liveState").textContent="MONITORING";$("liveIndicator").classList.remove("paused");
  checkLiveAlerts({initial:!liveInitialized});
  liveTimer=setInterval(checkLiveAlerts,(Number(preferences.pollInterval)||10)*1000);
}
function pauseLiveMonitoring(){
  liveActive=false;if(liveTimer){clearInterval(liveTimer);liveTimer=null;}
  $("toggleLive").textContent="Resume monitoring";$("liveState").textContent="PAUSED";$("liveIndicator").classList.add("paused");
}

async function refreshAll(){
  $("lastSync").textContent="Refreshing…";
  const results=await Promise.allSettled([stats(),health(),recentRows()]);
  if(results[0].status==="rejected"){ $("lastSync").textContent="Refresh failed";notify(results[0].reason.message);return; }
  const now=new Date().toLocaleString();$("lastSync").textContent=now;$("systemLast").textContent=now;
  if(results.some(x=>x.status==="rejected"))notify("Some dashboard sections could not be refreshed.");
}
function navigate(name){
  document.querySelectorAll(".page").forEach(x=>x.classList.toggle("active",x.id==="page-"+name));
  document.querySelectorAll(".nav").forEach(x=>x.classList.toggle("active",x.dataset.page===name));
  const btn=document.querySelector(`.nav[data-page="${name}"]`);$("crumb").textContent=btn?btn.textContent.trim():name;$("sidebar").classList.remove("open");
  if(name==="history")loadHistory().catch(e=>notify(e.message));if(name==="alerts")loadAlerts().catch(e=>notify(e.message));if(name==="analytics")loadAnalytics().catch(e=>{notify(`Analytics could not load: ${e.message}`);$("analyticsScope").textContent="API request failed";});if(name==="system")health().catch(e=>notify(e.message));if(name==="settings")syncPreferenceControls();
}
document.querySelectorAll(".nav").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.page)));
document.querySelectorAll("[data-goto]").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.goto)));
$("menuBtn").addEventListener("click",()=>$("sidebar").classList.toggle("open"));$("refreshBtn").addEventListener("click",refreshAll);
$("toggleLive").addEventListener("click",()=>liveActive?pauseLiveMonitoring():startLiveMonitoring());
$("historyRefresh").addEventListener("click",()=>loadHistory().catch(e=>notify(e.message)));
$("systemRefresh").addEventListener("click",()=>health().then(()=>notify("Health checks completed.")).catch(e=>notify(e.message)));
["historyPrediction","historyAlert","historySeverity"].forEach(id=>$(id).addEventListener("change",()=>{pageIndex=0;loadHistory().catch(e=>notify(e.message));}));
$("historySearch").addEventListener("input",()=>{const s=$("historySearch").value.trim().toLowerCase();const visible=s?window.currentHistory?.filter(x=>`${x.id} ${x.model||x.model_name||""}`.toLowerCase().includes(s))||[]:window.currentHistory||[];$("historyRows").innerHTML=rows(visible,"history");});
$("prev").addEventListener("click",()=>{if(pageIndex>0){pageIndex--;loadHistory().catch(e=>notify(e.message));}});$("next").addEventListener("click",()=>{if((pageIndex+1)*PAGE_SIZE<totalHistory){pageIndex++;loadHistory().catch(e=>notify(e.message));}});
["alertFilter","alertSeverity","alertFrom","alertTo"].forEach(id=>$(id).addEventListener("change",()=>loadAlerts().catch(e=>notify(e.message))));



// Stage 8.3: analytics built only from stored prediction records returned by the API.
let analyticsRecords = [];
let analyticsFiltered = [];
let anClassChart = null, anSeverityChart = null, anTimelineChart = null, anConfidenceChart = null;

async function fetchAllPredictionRecords() {
  const pageLimit = 100;
  let skip = 0, all = [], expected = null;
  while (true) {
    const response = await request(`/predictions?skip=${skip}&limit=${pageLimit}`);
    const batch = response.predictions || [];
    all = all.concat(batch);
    if (expected === null && Number.isFinite(Number(response.total_records))) {
      expected = Number(response.total_records);
    }
    skip += batch.length;
    if (!batch.length || batch.length < pageLimit || (expected !== null && skip >= expected)) break;
    if (skip >= 10000) break; // safety cap for a browser-side analytics request
  }
  return { records: all, expected };
}
function destroyAnalyticsCharts() {
  [anClassChart, anSeverityChart, anTimelineChart, anConfidenceChart].forEach(chart => chart?.destroy());
  anClassChart = anSeverityChart = anTimelineChart = anConfidenceChart = null;
}
function chartEmpty(canvasId, emptyId, hasData) {
  $(canvasId).style.display = hasData ? "block" : "none";
  $(emptyId).style.display = hasData ? "none" : "flex";
}
function renderAnalytics(records) {
  analyticsFiltered = records;
  const benign = records.filter(x => x.prediction === "Benign").length;
  const infiltration = records.filter(x => x.prediction === "Infiltration").length;
  const alerts = records.filter(x => x.alert_status === "ALERT").length;
  $("anTotal").textContent = fmt(records.length);
  $("anBenign").textContent = fmt(benign);
  $("anInfiltration").textContent = fmt(infiltration);
  $("anAlerts").textContent = fmt(alerts);
  destroyAnalyticsCharts();

  const textColor = "#9aadc2", gridColor = "#ffffff12";
  const doughnutOptions = { responsive:true, maintainAspectRatio:false, cutout:"65%", plugins:{legend:{position:"bottom",labels:{color:textColor,boxWidth:9,font:{size:10}}}} };
  chartEmpty("anClassChart","anClassEmpty",records.length > 0);
  if (records.length) anClassChart = new Chart($("anClassChart"), {
    type:"doughnut",
    data:{labels:["Benign","Infiltration"],datasets:[{data:[benign,infiltration],backgroundColor:["#35d49a","#ff687d"],borderWidth:0,hoverOffset:5}]},
    options:doughnutOptions
  });

  const severityCounts = {
    HIGH: records.filter(x => x.severity === "HIGH").length,
    MEDIUM: records.filter(x => x.severity === "MEDIUM").length,
    LOW: records.filter(x => x.severity === "LOW").length,
    NONE: records.filter(x => x.severity === "NONE").length,
    OTHER: records.filter(x => !["HIGH","MEDIUM","LOW","NONE"].includes(String(x.severity || "").toUpperCase())).length
  };
  const severityLabels = Object.keys(severityCounts).filter(k => severityCounts[k] > 0);
  chartEmpty("anSeverityChart","anSeverityEmpty",severityLabels.length > 0);
  if (severityLabels.length) anSeverityChart = new Chart($("anSeverityChart"), {
    type:"bar",
    data:{labels:severityLabels,datasets:[{label:"Records",data:severityLabels.map(k=>severityCounts[k]),backgroundColor:["#ff687d","#f1b95e","#5baaff","#35d49a","#8298b0"],borderRadius:6,maxBarThickness:48}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{ticks:{color:textColor},grid:{display:false}},y:{beginAtZero:true,ticks:{color:textColor,precision:0},grid:{color:gridColor}}}}
  });

  const byHour = new Map();
  records.forEach(record => {
    if (!record.created_at) return;
    const d = new Date(record.created_at);
    if (Number.isNaN(d.getTime())) return;
    const key = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")} ${String(d.getHours()).padStart(2,"0")}:00`;
    if (!byHour.has(key)) byHour.set(key,{Benign:0,Infiltration:0,Other:0});
    const bucket = byHour.get(key);
    if (record.prediction === "Benign") bucket.Benign++;
    else if (record.prediction === "Infiltration") bucket.Infiltration++;
    else bucket.Other++;
  });
  const timeKeys = [...byHour.keys()].sort();
  chartEmpty("anTimelineChart","anTimelineEmpty",timeKeys.length > 0);
  if (timeKeys.length) anTimelineChart = new Chart($("anTimelineChart"), {
    type:"line",
    data:{labels:timeKeys.map(k=>k.slice(5)),datasets:[
      {label:"Benign",data:timeKeys.map(k=>byHour.get(k).Benign),borderColor:"#35d49a",backgroundColor:"#35d49a22",tension:.25,fill:false},
      {label:"Infiltration",data:timeKeys.map(k=>byHour.get(k).Infiltration),borderColor:"#ff687d",backgroundColor:"#ff687d22",tension:.25,fill:false}
    ]},
    options:{responsive:true,maintainAspectRatio:false,interaction:{mode:"index",intersect:false},plugins:{legend:{position:"bottom",labels:{color:textColor,boxWidth:9,font:{size:10}}}},scales:{x:{ticks:{color:textColor,maxRotation:45},grid:{display:false}},y:{beginAtZero:true,ticks:{color:textColor,precision:0},grid:{color:gridColor}}}}
  });

  const confidenceRecords = records.filter(x => Number.isFinite(Number(x.infiltration_probability)));
  const confidenceBuckets = [0,0,0,0,0];
  confidenceRecords.forEach(x => {
    const p = Number(x.infiltration_probability);
    const index = p < 20 ? 0 : p < 40 ? 1 : p < 60 ? 2 : p < 80 ? 3 : 4;
    confidenceBuckets[index]++;
  });
  chartEmpty("anConfidenceChart","anConfidenceEmpty",confidenceRecords.length > 0);
  if (confidenceRecords.length) anConfidenceChart = new Chart($("anConfidenceChart"), {
    type:"bar",
    data:{labels:["0–19.99%","20–39.99%","40–59.99%","60–79.99%","80–100%"],datasets:[{label:"Records",data:confidenceBuckets,backgroundColor:"#5baaff",borderRadius:6,maxBarThickness:42}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{ticks:{color:textColor,maxRotation:35,minRotation:0},grid:{display:false}},y:{beginAtZero:true,ticks:{color:textColor,precision:0},grid:{color:gridColor}}}}
  });
}
function applyAnalyticsFilters() {
  const selectedClass = $("analyticsClass").value;
  const from = $("analyticsFrom").value ? new Date($("analyticsFrom").value + "T00:00:00") : null;
  const to = $("analyticsTo").value ? new Date($("analyticsTo").value + "T23:59:59.999") : null;
  if (from && to && from > to) { notify("The start date must be earlier than or equal to the end date."); return; }
  const filtered = analyticsRecords.filter(record => {
    if (selectedClass && record.prediction !== selectedClass) return false;
    if (from || to) {
      if (!record.created_at) return false;
      const date = new Date(record.created_at);
      if (Number.isNaN(date.getTime()) || (from && date < from) || (to && date > to)) return false;
    }
    return true;
  });
  renderAnalytics(filtered);
  $("analyticsScope").textContent = `${filtered.length.toLocaleString()} displayed from ${analyticsRecords.length.toLocaleString()} fetched records`;
}
async function loadAnalytics() {
  $("analyticsScope").textContent = "Loading prediction records…";
  const result = await fetchAllPredictionRecords();
  analyticsRecords = result.records;
  applyAnalyticsFilters();
  $("analyticsUpdated").textContent = `Updated ${new Date().toLocaleString()}`;
  if (result.expected !== null && result.records.length < result.expected) {
    $("analyticsScope").textContent += ` · API page retrieval returned ${result.records.length} of ${result.expected} records`;
  }
}
function exportAnalyticsCSV() {
  if (!analyticsFiltered.length) { notify("There are no filtered records to export."); return; }
  const columns = ["id","prediction","benign_probability","infiltration_probability","alert_status","severity","model","created_at"];
  const csvCell = value => `"${String(value ?? "").replace(/"/g,'""')}"`;
  const csv = [columns.join(","), ...analyticsFiltered.map(record => columns.map(key=>csvCell(record[key])).join(","))].join("\r\n");
  const blob = new Blob([csv],{type:"text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a"); link.href=url; link.download="cyberguard-traffic-analytics.csv"; link.click();
  URL.revokeObjectURL(url);
}
["analyticsClass","analyticsFrom","analyticsTo"].forEach(id => $(id).addEventListener("change",applyAnalyticsFilters));
$("analyticsRefresh").addEventListener("click",()=>loadAnalytics().catch(e=>{notify(`Analytics could not load: ${e.message}`);$("analyticsScope").textContent="API request failed";}));
$("analyticsReset").addEventListener("click",()=>{$("analyticsClass").value="";$("analyticsFrom").value="";$("analyticsTo").value="";applyAnalyticsFilters();});
$("analyticsExport").addEventListener("click",exportAnalyticsCSV);

// Stage 8.2: analyst investigation workspace.
// Case status and notes are stored only in this browser; the current API has
// no case-management persistence endpoint and the prediction schema is unchanged.
const CASE_STORAGE_KEY = "cyberguard.local.investigation.cases.v1";
function readLocalCases() {
  try { return JSON.parse(localStorage.getItem(CASE_STORAGE_KEY) || "{}"); }
  catch { return {}; }
}
function saveLocalCases(cases) {
  localStorage.setItem(CASE_STORAGE_KEY, JSON.stringify(cases));
}
function openInvestigation(id) {
  const record = (window.currentAlerts || []).find(x => String(x.id) === String(id));
  if (!record) { notify("That alert is no longer in the currently loaded alert page. Refresh the alert list."); return; }
  const cases = readLocalCases();
  const localCase = cases[String(id)] || { status: "Open", notes: "" };
  const benign = Number(record.benign_probability ?? 0);
  const infiltration = Number(record.infiltration_probability ?? 0);
  $("investigationTitle").textContent = `Alert #${record.id} investigation`;
  $("investigationSubtitle").textContent = `${record.prediction || "Recorded prediction"} · ${record.severity || "Severity not supplied"} · ${dateFmt(record.created_at)}`;
  $("investigationBody").innerHTML = `
    <div class="investigation-banner ${record.alert_status==="ALERT"?"alert-banner":"normal-banner"}">
      <div><span>MODEL DECISION</span><strong>${esc(record.prediction || "Unknown")}</strong></div>
      <div><span>ALERT STATUS</span><strong>${esc(record.alert_status || "—")}</strong></div>
      <div><span>SEVERITY</span><strong>${esc(record.severity || "—")}</strong></div>
    </div>
    <div class="investigation-grid">
      <article class="investigation-card">
        <label>MODEL OUTPUT</label><h3>Class probabilities</h3>
        <div class="investigation-prob"><div><span>Infiltration</span><b>${infiltration.toFixed(2)}%</b></div><div class="bar"><i style="width:${Math.max(0,Math.min(100,infiltration))}%;background:var(--red)"></i></div></div>
        <div class="investigation-prob"><div><span>Benign</span><b>${benign.toFixed(2)}%</b></div><div class="bar"><i style="width:${Math.max(0,Math.min(100,benign))}%;background:var(--green)"></i></div></div>
        <p class="muted">These values are the classifier's returned class probabilities, not independently verified attack certainty.</p>
      </article>
      <article class="investigation-card">
        <label>RECORD DETAILS</label><h3>Prediction metadata</h3>
        <dl class="metadata-list">
          <div><dt>Prediction ID</dt><dd>#${esc(record.id)}</dd></div>
          <div><dt>Model</dt><dd>${esc(record.model || record.model_name || "Not supplied")}</dd></div>
          <div><dt>Created at</dt><dd>${esc(dateFmt(record.created_at))}</dd></div>
          <div><dt>Alert status</dt><dd>${esc(record.alert_status || "Not supplied")}</dd></div>
        </dl>
      </article>
    </div>
    <div class="investigation-limit"><strong>Evidence boundary</strong><p>The current predictions API stores classification, probabilities, severity, model and timestamp. It does not return source/destination IP addresses, ports, packet captures, raw flow features or external threat-intelligence matches. Those details are not inferred or fabricated here.</p></div>
    <div class="case-workspace">
      <div><label>LOCAL ANALYST CASE STATUS</label><select id="caseStatus"><option ${localCase.status==="Open"?"selected":""}>Open</option><option ${localCase.status==="Under Review"?"selected":""}>Under Review</option><option ${localCase.status==="Closed"?"selected":""}>Closed</option></select></div>
      <div><label>INVESTIGATION NOTES</label><textarea id="caseNotes" placeholder="Record your review notes…">${esc(localCase.notes || "")}</textarea></div>
      <div class="case-actions"><small>Saved in this browser only. Not sent to PostgreSQL.</small><button class="primary" id="saveCase">Save local case notes</button><button class="secondary" id="exportCase">Export alert JSON</button></div>
    </div>`;
  $("investigationBackdrop").classList.remove("hidden");
  $("saveCase").addEventListener("click", () => {
    const updated = readLocalCases();
    updated[String(id)] = { status: $("caseStatus").value, notes: $("caseNotes").value, updated_at: new Date().toISOString() };
    try { saveLocalCases(updated); notify(`Local investigation notes saved for alert #${id}.`); }
    catch { notify("Could not save notes in this browser. Check browser storage settings."); }
  });
  $("exportCase").addEventListener("click", () => {
    const payload = { prediction_record: record, local_case: { status: $("caseStatus").value, notes: $("caseNotes").value }, export_scope: "Current API record plus browser-local analyst notes" };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type:"application/json"});
    const url = URL.createObjectURL(blob); const a = document.createElement("a");
    a.href=url; a.download=`cyberguard-alert-${id}-investigation.json`; a.click(); URL.revokeObjectURL(url);
  });
}
$("alertRows").addEventListener("click", event => {
  const button = event.target.closest("[data-investigate]");
  if (button) openInvestigation(button.dataset.investigate);
});
function closeInvestigation() { $("investigationBackdrop").classList.add("hidden"); }
$("closeInvestigation").addEventListener("click", closeInvestigation);
$("investigationBackdrop").addEventListener("click", event => { if(event.target === $("investigationBackdrop")) closeInvestigation(); });
document.addEventListener("keydown", event => { if(event.key === "Escape") closeInvestigation(); });

function parsePayload(){
  let p;try{p=JSON.parse($("payload").value);}catch(e){throw Error("Invalid JSON: "+e.message);}
  if(!p||Array.isArray(p)||typeof p!=="object"||!p.features||Array.isArray(p.features)||typeof p.features!=="object")throw Error('Body must have the form {"features": {...}}.');
  const entries=Object.entries(p.features);if(!entries.length)throw Error("The features object is empty.");
  for(const [k,v] of entries)if(v!==null&&(typeof v!=="number"||!Number.isFinite(v)))throw Error(`Feature "${k}" must be a finite number or null.`);
  return p;
}
$("validate").addEventListener("click",()=>{try{const p=parsePayload();$("payloadHint").textContent=`Valid JSON. ${Object.keys(p.features).length} feature values supplied; backend validates exact feature names.`;$("payloadHint").style.color="var(--green)";notify("JSON syntax and value types are valid.");}catch(e){$("payloadHint").textContent=e.message;$("payloadHint").style.color="var(--red)";notify(e.message);}});
$("predict").addEventListener("click",async()=>{
  const b=$("predict");try{const p=parsePayload();b.disabled=true;b.textContent="Submitting…";const r=await request("/predict",{method:"POST",body:JSON.stringify(p)});showResult(r);notify("Prediction response received.");await refreshAll();}
  catch(e){$("payloadHint").textContent=e.message;$("payloadHint").style.color="var(--red)";notify(e.message);}finally{b.disabled=false;b.textContent="Run prediction ↗";}
});
function showResult(r){
  $("resultPlaceholder").classList.add("hidden");const el=$("result");el.classList.remove("hidden");
  const benign=Number(r.probability?.benign??0),inf=Number(r.probability?.infiltration??0),attack=r.prediction==="Infiltration";
  el.innerHTML=`<label>MODEL CLASSIFICATION</label><h2 style="color:${attack?"var(--red)":"var(--green)"}">${esc(r.prediction||"Unknown")}</h2><small class="muted">Model: ${esc(r.model||"Random Forest")}</small>
  <div class="prob"><div class="prob-head"><span>Benign probability</span><strong>${benign.toFixed(2)}%</strong></div><div class="bar"><i style="width:${Math.min(100,Math.max(0,benign))}%;background:var(--green)"></i></div>
  <div class="prob-head"><span>Infiltration probability</span><strong>${inf.toFixed(2)}%</strong></div><div class="bar"><i style="width:${Math.min(100,Math.max(0,inf))}%;background:var(--red)"></i></div></div>
  <div class="result-facts"><div>Alert status<strong>${esc(r.alert_status||"—")}</strong></div><div>Severity<strong>${esc(r.severity||"—")}</strong></div><div>Threshold<strong>${Number(r.threshold??0).toFixed(2)}</strong></div><div>Prediction ID<strong>${esc(r.prediction_id??"Not returned")}</strong></div></div>`;
}
function savePreferences(){
  preferences={
    liveEnabled:$("prefLiveEnabled").checked,
    pollInterval:[10,30,60].includes(Number($("prefPollInterval").value))?Number($("prefPollInterval").value):DEFAULT_PREFS.pollInterval,
    compact:$("prefCompact").checked,
    accent:["blue","cyan","violet"].includes($("prefAccent").value)?$("prefAccent").value:DEFAULT_PREFS.accent,
    reduceMotion:$("prefReduceMotion").checked
  };
  try{
    localStorage.setItem("cyberguard_prefs",JSON.stringify(preferences));
    applyPreferences();
    if(preferences.liveEnabled)startLiveMonitoring();else pauseLiveMonitoring();
    $("settingsFeedback").textContent=`Saved locally at ${new Date().toLocaleTimeString()}.`;
    notify("Dashboard preferences saved in this browser.");
  }catch(error){
    $("settingsFeedback").textContent="Could not save preferences. Check browser storage permissions.";
    notify("Could not save preferences.");
  }
}
$("savePrefs").addEventListener("click",savePreferences);
$("resetPrefs").addEventListener("click",()=>{
  preferences={...DEFAULT_PREFS};syncPreferenceControls();savePreferences();
  $("settingsFeedback").textContent="Default preferences restored.";
});
$("exportPrefs").addEventListener("click",()=>{
  const blob=new Blob([JSON.stringify({application:"CyberGuard",exported_at:new Date().toISOString(),preferences},null,2)],{type:"application/json"});
  const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download="cyberguard-preferences.json";a.click();URL.revokeObjectURL(url);
});
["prefLiveEnabled","prefPollInterval","prefCompact","prefAccent","prefReduceMotion"].forEach(id=>$(id).addEventListener("change",()=>$("settingsFeedback").textContent="Unsaved changes — select Save preferences to apply."));
function tick(){ $("clock").textContent=new Date().toLocaleTimeString(); }
applyPreferences();syncPreferenceControls();tick();setInterval(tick,1000);refreshAll();if(preferences.liveEnabled)startLiveMonitoring();else pauseLiveMonitoring();
