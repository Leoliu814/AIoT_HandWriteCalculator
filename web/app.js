'use strict';
const $ = id => document.getElementById(id);
const all = sel => Array.from(document.querySelectorAll(sel));
const pretty = s => (s || '').replaceAll('*','×').replaceAll('/','÷').replaceAll('-','−');
const names = {pad:'手写板',unit:'UnitV2',photo:'照片'};
const examples = {change:'12-7',order:'128+36*2',right:'36/4=9',mistake:'12*8=86'};
const inkpad=$('inkpad');
let tab='unit',strokes,cur=null,ink=null,version=0,padTimer,toastTimer;
let trial=0,lastHeartbeat=0,turns=0,lastFrame=null;
let session=0,live=false,paused=false,photo='',deviceBusy=false,previousReadings=[];
let demo=true,filter=false,penLines=[],undoStack=[];
let savedPadReading=null,editSnapshot=null;
let historyList=[];
try {historyList=JSON.parse(localStorage.getItem('pm.records')||'[]').slice(0,60);} catch {}
function msg(text){
  clearTimeout(toastTimer);$('toast').textContent=text;$('toast').hidden=false;
  toastTimer=setTimeout(()=>$('toast').hidden=true,2700);
}
async function api(path,body={}){
  const response=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  let data;
  try {data=await response.json();}catch{throw Error('本地服务未响应，请重新运行启动脚本');}
  if(!response.ok)throw Error(data.error||'请求未完成');
  return data;
}
function textNode(tag,text,cls){
  const el=document.createElement(tag);el.textContent=text;
  if(cls)el.className=cls;
  return el;
}
function showInfo(title,paragraphs) {
  $('dialogTitle').textContent=title;$('dialogBody').replaceChildren(...paragraphs.map(p=>textNode('p',p)));
  $('details').showModal();
}
function showHelp(){
  showInfo('在白纸上直接计算',[
    '普通纸上用深色笔写算式。多题可以分行，或在同一行隔开约两个字的空白。每次最多显示 6 道题。',
    '写 12+7 或 12+7= 会自动计算。写 12+7=19 则自动批改。支持 +、−、×、÷ 和多位整数。除号用两点一横更稳。',
    'UnitV2 会自动校正左右倾斜的算式，预览保持原方向。请让整行入镜，停笔后移开手。若画面倒置或竖拍，点「旋转」。',
    '手写板可直接连贯书写。开启「用 UnitV2 识别手写」将笔迹送至设备。照片在本机识别，可导入 JPG 或 PNG。',
    '多题按行编号，点击编号或题目可切换。实时预览会在选择时定格。橙色字符表示存疑，已按当前原文先试算。',
    '识别原文有误可点「修正」编辑当前题。修正只影响读数，不更改原图。点击「计算」或「批改」保存记录，自动预览不会写入记录。'
  ]);
}
async function route(){
  try{
    const s=await (await fetch('/api/status')).json();
    $('route').classList.toggle('ok',s.route&&s.paired);
    $('route').querySelector('span').textContent=live?'相机运行中':s.route?(s.paired?'UnitV2 直连':'待配对'):'离线可用';
    $('route').title=s.route?'检测到 10.254.239.x 网卡，点击打开相机页':'尚未检测到设备直连网卡';
  }catch{$('route').classList.remove('ok');$('route').querySelector('span').textContent='服务离线';}
}
function storeRecords(){
  try{localStorage.setItem('pm.records',JSON.stringify(historyList));}catch{msg('浏览器未允许保存历史');}
  renderRecords();
}
function saveResult(outcome,source=names[tab],edited=false,provisional=false) {
  if(!outcome)return;
  const record={...outcome,when:Date.now(),source,edited,provisional,question:problems.length>1?activeIndex+1:null};
  const last=historyList[0];
  if(last&&last.expression===record.expression&&last.answer===record.answer&&last.mode===record.mode&&
      last.source===record.source&&last.question===record.question&&!!last.provisional===provisional&&record.when-last.when<1800)return;
  historyList.unshift(record);historyList.length=Math.min(historyList.length,60);
  storeRecords();msg('已保存到计算记录');
}
function renderRecords(){
  const rows=historyList.filter(e=>!filter||(!e.provisional&&e.correct===false));
  $('count').textContent=rows.length;$('emptyHistory').disabled=!historyList.length;
  $('records').replaceChildren();
  if(!rows.length){
    $('records').append(textNode('p',filter?'暂时没有错题':'点击「计算」或「批改」，在这里回看记录。','empty'));return;
  }
  for(const row of rows){
    const el=document.createElement('div');el.className='row';
    const action=row.provisional?'试算 · 待核对':row.mode==='check'?(row.correct?'回答正确':'需要订正'):'已计算';
    const remove=textNode('button','×','icon');remove.title='删除本条记录';
    remove.onclick=()=>{historyList=historyList.filter(item=>item!==row);storeRecords();};
    const timeLabel=new Date(row.when);
    const time=textNode('time',timeLabel.toLocaleTimeString('zh-CN',{hour12:false}));
    time.title=timeLabel.toLocaleString('zh-CN');
    el.append(time,textNode('small',row.source+(row.edited?' · 修正':'')),
      textNode('b',row.expression+(row.answer?' = '+row.answer:'')),
      textNode('span',(row.correct===false&&!row.provisional?'正解 ':'= ')+row.result),
      textNode('span',action,row.provisional?'tentative':row.correct===false?'wrong':'good'),remove);
    $('records').append(el);
  }
}

// The selected question is a row in the current frame, never a text key.
// Identical exercises at different locations can be edited independently.
let problems=[],activeIndex=0,hideAnswers=false,listKey='';
function resetProblems(){
  problems=[];activeIndex=0;hideAnswers=false;listKey='';
  $('problemList').replaceChildren();$('markers').replaceChildren();
  $('problems').hidden=$('markers').hidden=true;
  $('problems').parentElement.classList.remove('multiple');
}
function fitMarkers(){
  if($('markers').hidden)return;
  const frame=$('frame'),w=frame.clientWidth,h=frame.clientHeight;
  if(!frame.naturalWidth||!w||!h)return;
  const scale=Math.min(w/frame.naturalWidth,h/frame.naturalHeight);
  const width=scale*frame.naturalWidth,height=scale*frame.naturalHeight;
  // Match object-fit:contain, including the gutters in portrait mode.
  Object.assign($('markers').style,{width:width+'px',height:height+'px',
    left:(w-width)/2+'px',top:(h-height)/2+'px'});
}
function selectProblem(index){
  if(!problems[index])return;
  if(live&&!paused)togglePause();
  ++version;activeIndex=index;
  renderCurrent();
}
function problemSummary(row){
  const out=row.outcome;
  if(hideAnswers)return '查看';
  if(!out)return '待核对';
  if(row.provisional)return '试算 '+out.result;
  if(out.correct===true)return '✓ 正确';
  if(out.correct===false)return '正解 '+out.result;
  return '= '+out.result.replace('-','−');
}
function updateProblemList(){
  const many=problems.length>1;
  $('problems').hidden=!many;
  $('problems').parentElement.classList.toggle('multiple',many);
  $('markers').hidden=!many||tab==='pad';
  if(!many){
    if(listKey){$('problemList').replaceChildren();$('markers').replaceChildren();listKey='';}
    return;
  }
  const key=JSON.stringify(problems.map(p=>[p.text,problemSummary(p),p.provisional]));
  if(key!==listKey){
    const oldScroll=$('problemList').scrollTop;
    $('problemList').replaceChildren();$('markers').replaceChildren();
    $('problemTotal').textContent='识别到 '+problems.length+' 道题';
    problems.forEach((row,i)=>{
      const button=textNode('button','','problemRow');
      const summary=problemSummary(row);
      const state=hideAnswers?'':row.provisional||!row.outcome?'tentative':
        row.outcome.correct===false?'wrong':'good';
      button.type='button';
      button.append(textNode('span',String(i+1),'indexDot'),textNode('b',pretty(row.text)),
        textNode('span',summary,state));
      button.onclick=()=>selectProblem(i);
      $('problemList').append(button);
      if(tab!=='pad'){
        const pin=textNode('button',String(i+1),'pin');
        pin.type='button';pin.setAttribute('aria-label','查看第 '+(i+1)+' 题');
        pin.onclick=()=>selectProblem(i);$('markers').append(pin);
      }
    });
    $('problemList').scrollTop=oldScroll;listKey=key;
  }
  problems.forEach((row,i)=>{
    const selected=String(i===activeIndex);
    $('problemList').children[i].setAttribute('aria-pressed',selected);
    const pin=$('markers').children[i];
    if(!pin)return;
    pin.setAttribute('aria-pressed',selected);
    pin.hidden=!row.box;
    if(!row.box)return;
    const [x,y,,h]=row.box;
    pin.style.left='clamp(14px, calc('+(x*100)+'% - 19px), 100% - 14px)';
    pin.style.top='clamp(14px, '+((x<.052?y:y+h/2)*100)+'%, 100% - 14px)';
  });
  fitMarkers();
}
function renderCurrent(){
  const row=problems[activeIndex];
  if(!row)return;
  const display=hideAnswers?{...row,issue:'点击下方按钮计算或批改',outcome:null}:row;
  render(display);updateProblemList();
  if(problems.length>1){
    $('outTitle').textContent='第 '+(activeIndex+1)+' 题 · '+$('outTitle').textContent;
    if(tab!=='pad')showAlignment(row);
  }
}
function acceptRead(obj,show=true){
  if(!obj?.found){clearRead(obj?.issue);return;}
  problems=(obj.lines?.length?obj.lines:[obj]).map(row=>({
    device:obj.device,ms:obj.ms,seq:obj.seq,...row
  }));
  activeIndex=0;hideAnswers=!show;
  renderCurrent();
}
function replaceCurrent(obj){
  if(!problems.length){acceptRead(obj);return;}
  problems[activeIndex]={...problems[activeIndex],...obj};
  hideAnswers=false;renderCurrent();
}

function clearRead(note='写下一行算式，这里就会显示结果'){
  cur=null;resetProblems();
  $('outTitle').textContent='计算结果';$('formula').textContent='';$('value').textContent='—';$('value').className='';
  $('detail').textContent=note;$('verdict').textContent='';$('tokens').textContent='等待输入';$('latency').textContent='';
  $('tokens').className='emptyLine';$('revise').hidden=true;
  $('recognitionHint').textContent='可直接识别算式或带答案的等式。';
  if(tab==='unit')$('calculate').disabled=$('check').disabled=true;
}
function render(obj){
  if(!obj || !obj.found){clearRead(obj?.issue);return;}
  cur=obj;
  const data=obj.outcome;
  const checking=obj.mode==='check';
  const trial=!!(data&&obj.provisional);
  $('outTitle').textContent=trial?'试算结果':checking?'批改结果':'计算结果';
  $('verdict').className=trial?'trial':data?.correct===false?'bad':'';
  $('verdict').textContent=trial?'请核对笔迹':data?(checking?(data.correct?'✓ 回答正确':'× 需要订正'):''):(obj.expression?'待确认':'');
  $('formula').textContent=pretty(obj.expression).split(/([+×÷−])/).join(' ').trim()+(data?' =':'');
  $('value').textContent=data?data.result.replace('-','−'):'—';
  $('value').className=!data?'':data.result.length>8?'long':data.result.length>5?'medium':'';
  $('detail').textContent=data?(checking?'你的答案 '+data.answer+(data.correct?'，答对了！':'，请再算一次。'):
    (data.approx|| (obj.manual?'已按修正后的算式计算':obj.localCalculation?'UnitV2 识别，本机计算':obj.device==='UnitV2'?'UnitV2 端计算':'按运算顺序计算'))):obj.issue;
  if(trial){
    $('detail').textContent=checking?('按当前读数，答案 '+data.answer+(data.correct?' 与结果一致':' 与结果不符')):
      (data.approx?data.approx+' · ':'')+'已按当前读数试算';
  }
  $('latency').textContent=obj.manual?'已手动修正':(obj.device==='UnitV2'?'板端':'本机')+' · '+Math.max(1,Math.round(obj.ms||0))+' ms';
  $('tokens').className='';$('tokens').replaceChildren();
  for(const [i,s] of Array.from(pretty(obj.text)).entries()){
    $('tokens').append(textNode('span',s,obj.uncertain?.includes(i)?'low':''));
  }
  $('revise').hidden=false;
  $('recognitionHint').textContent=obj.uncertain?.length?'橙色字符可能有误。点「修正」可重新计算。':obj.manual?
    '已保留原笔迹，重新书写后会再次识别。':'请核对读数，识别有误时可编辑整行。';
  $('calculate').disabled=$('check').disabled=false;
}
function edit(){
  if(!cur)return;
  if(live&&!paused)togglePause();
  editSnapshot=cur;
  $('correction').value=pretty(cur.text);
  $('editWarn').textContent='';
  $('editDialog').showModal();$('correction').focus();
}
async function confirmEdit(event){
  event.preventDefault();
  const text=$('correction').value.replace(/\s/g,'');
  if(!text){$('editWarn').textContent='请填写一行算式';return;}
  try{
    const data=await api('review',{text,mode:'auto'});
    if(!data.outcome){$('editWarn').textContent=data.issue;return;}
    if(!$('editDialog').open||!editSnapshot)return;
    ++version;
    $('editDialog').close();
    replaceCurrent({...data,device:'PC',manual:true});
    msg('已更新读数');
  }catch(e){$('editWarn').textContent=e.message;}
}
function draw(ctx,lines){
  ctx.save();
  for(const line of lines){
    const pts=line.pts;
    if(!pts.length)continue;
    ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=line.width||9;
    ctx.globalCompositeOperation=line.erase?'destination-out':'source-over';
    ctx.strokeStyle=ctx.fillStyle='#172e38';
    ctx.beginPath();ctx.moveTo(...pts[0]);
    for(let i=1;i<pts.length;i++)ctx.lineTo(...pts[i]);
    ctx.stroke();
    if(pts.length===1||pts.every(p=>Math.hypot(p[0]-pts[0][0],p[1]-pts[0][1])<3)){
      ctx.beginPath();ctx.arc(...pts[0],ctx.lineWidth*.58,0,2*Math.PI);ctx.fill();
    }
  }
  ctx.restore();
}
function word(text,w,h){
  const widths={'1':56,'+':86,'-':88,'*':84,'/':88,'=':87,'7':79};
  const advance=ch=>(widths[ch]||78);
  const total=Array.from(text).reduce((a,c)=>a+advance(c),0);
  const scale=Math.min((w*.82)/total,h/154,1.86);
  let cursor=(w-total*scale)/2;
  const lines=[];
  for(const ch of text){
    const glyph=strokes[ch],a=advance(ch);
    const xs=glyph.flat().map(p=>p[0]);
    const center=(Math.min(...xs)+Math.max(...xs))/2;
    for(const path of glyph){
      lines.push({pts:path.map(([x,y])=>[cursor+(x-center+a/2)*scale,h/2+(y-56)*scale]),width:scale*(path.length===2?10:6.6)});
    }
    cursor+=a*scale;
  }
  return lines;
}
function paint(){
  const ctx=inkpad.getContext('2d');
  ctx.clearRect(0,0,inkpad.width,inkpad.height);draw(ctx,penLines);
}
function padImage(){
  const c=document.createElement('canvas');c.width=inkpad.width;c.height=inkpad.height;
  const ctx=c.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,c.width,c.height);
  ctx.drawImage(inkpad,0,0);
  return c.toDataURL('image/png').split(',')[1];
}
// A correction belongs to one row of a particular drawing. Restoring just
// the current text would collapse a multi-problem drawing to a single line.
function padReading(){
  if(!penLines.length||!problems.length)return null;
  return {rows:problems.slice(),index:activeIndex,hidden:hideAnswers};
}
function restorePadReading(reading){
  if(!reading)return false;
  clearTimeout(padTimer);++version;
  problems=reading.rows.slice();activeIndex=reading.index;hideAnswers=reading.hidden;
  renderCurrent();return true;
}
function snapshot(){
  if(undoStack.length>=55)undoStack.shift();
  undoStack.push({lines:penLines.slice(),reading:padReading(),demo});$('undo').disabled=false;
}
function resetPad(){
  penLines=[];demo=false;eraser(false);paint();
}
function updateHint(){
  $('padHint').textContent=$('eraser').getAttribute('aria-pressed')==='true'?'拖过要擦除的笔迹。再点一次「擦除」切换回笔。':
    demo?'在减号上添一竖，看看结果会怎么变。':'多题请分行或明显隔开，写上答案还能自动批改。';
}
function eraser(on){
  $('eraser').setAttribute('aria-pressed',String(on));$('pad').classList.toggle('erasing',on);updateHint();
}
function deferRead(){
  clearTimeout(padTimer);++version;
  if(!penLines.length){clearRead();return;}
  if(!$('auto').checked){clearRead('写完后点击计算或批改');return;}
  padTimer=setTimeout(()=>run('auto',false),420);
}
function makePad(){
  function point(event){
    const b=inkpad.getBoundingClientRect();
    return [Math.max(0,Math.min(inkpad.width,(event.clientX-b.left)*inkpad.width/b.width)),
      Math.max(0,Math.min(inkpad.height,(event.clientY-b.top)*inkpad.height/b.height))];
  }
  inkpad.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0||ink)return;
    e.preventDefault();snapshot();clearTimeout(padTimer);++version;
    demo=false;updateHint();clearRead('正在书写…');
    const erase=$('eraser').getAttribute('aria-pressed')==='true';
    ink={id:e.pointerId,pts:[point(e)],erase,width:erase?51:10};
    penLines.push(ink);inkpad.setPointerCapture(e.pointerId);paint();
  };
  inkpad.onpointermove=e=>{
    if(!ink||ink.id!==e.pointerId)return;
    const events=e.getCoalescedEvents?.()||[];
    for(const ev of events.length?events:[e])ink.pts.push(point(ev));
    paint();
  };
  inkpad.onpointerup=inkpad.onpointercancel=inkpad.onlostpointercapture=e=>{
    if(!ink||ink.id!==e.pointerId)return;
    if(e.type==='pointerup')ink.pts.push(point(e));
    ink=null;paint();deferRead();
  };
  $('undo').disabled=true;
}
function loadExample(name,initial=false){
  if(!strokes)return;
  if(!initial)snapshot();
  resetPad();demo=name==='change';updateHint();
  penLines=word(examples[name],inkpad.width,inkpad.height);paint();clearRead('正在识别…');
  run('auto',false);
}
async function run(mode='auto',save=true){
  clearTimeout(padTimer);
  const ticket=++version, source=names[tab];
  try{
    let result;
    // Switching calculation/grading mode or saving never re-reads a different row.
    if(save&&problems.length){
      if(tab==='unit'&&live&&!paused)togglePause();
      const current=problems[activeIndex];
      result=current;
      if(current.mode!==mode||!current.outcome){
        const data=await api('review',{text:current.text,mode});
        result={...current,...data,uncertain:current.uncertain,
          provisional:!!data.outcome&&!!current.uncertain?.length,
          localCalculation:current.device==='UnitV2'};
      }
      if(ticket!==version)return;
      replaceCurrent(result);
    }else{
      if(tab==='unit'){msg('请将算式完整放入画面，稍等片刻');return;}
      if(tab==='photo'&&!photo){msg('请先选择一张照片');return;}
      if(tab==='pad'&&!penLines.length){clearRead('请先写下算式');return;}
      const onBoard=tab==='pad'&&$('onBoard').checked;
      if(onBoard)$('latency').textContent='识别中…';
      result=await api(tab,{image:tab==='pad'?padImage():photo,mode,onBoard});
      if(ticket!==version)return;
      if(tab==='photo')mark(result);
      acceptRead(result);
    }
    if(save&&cur?.outcome)saveResult(cur.outcome,source,!!cur.manual,!!cur.provisional);
  }catch(e){if(ticket===version){clearRead(e.message);msg(e.message);}}
}

function stageReset(){
  delete $('frame').dataset.seq;
  $('stage').classList.remove('on');$('startCard').hidden=false;$('media').hidden=true;$('frame').removeAttribute('src');
  $('choose').hidden=true;$('stop').hidden=true;$('pause').hidden=true;$('pause').textContent='定格';$('rotate').hidden=true;
  $('captureTitle').textContent=tab==='unit'?'UnitV2 相机':'算式照片';
  $('stageTitle').textContent=tab==='unit'?'在普通白纸上直接写算式':'导入纸上算式';
  $('stageHint').textContent=tab==='unit'?'多题可分行或留白并排写。完整入镜后自动计算，写上答案还能批改。':'可识别单题和多题，支持 JPG、PNG，也可直接拖入图片。';
  $('start').textContent=tab==='unit'?'开启相机':'选择照片';
  $('tryProject').hidden=tab!=='unit';$('project').hidden=true;
  $('selftest').hidden=tab!=='unit';$('photoDemos').hidden=tab==='unit';
  $('cameraHint').textContent=tab==='unit'?'相机未开启。点击「板端自检」可验证设备。':'照片在本机识别，不会保存。';
  showAlignment(null);
  $('start').disabled=deviceBusy;
  $('calculate').disabled=$('check').disabled=tab!=='pad';
}
function setMedia(src){
  $('stage').classList.add('on');$('startCard').hidden=true;$('media').hidden=false;
  $('frame').src=src;$('rotate').hidden=false;
}
// The live preview keeps its orientation. Only the OCR strip is deskewed.
function showAlignment(res){
  const el=$('press');
  const height=res?.found&&res.height?'字高约 '+Math.round(res.height)+' px':'';
  const angle=Math.round(Math.abs(res?.tilt||0));
  const corrected=height&&angle>=3;
  el.textContent=corrected?'已校正约 '+angle+'°':height;
  el.title=corrected?height+'，只校正识别区域，预览保持原方向':'';
}
function mark(res){
  $('cameraHint').textContent=res.found?(tab==='unit'?'读到笔迹 · 保持画面稳定':'已读取笔迹 · 可旋转照片或修正读数'):res.issue;
  showAlignment(res);
  if(tab==='photo')$('calculate').disabled=$('check').disabled=!res.found;
}
function setBusy(on){
  deviceBusy=on;
  for(const id of ['start','selftest','tryProject'])$(id).disabled=on;
}
let openingCamera=false,nativePreview=false,previewURL='',previewGeneration=0,shownSeq=0,readSeq=0;
let liveTicks=[],lastDetection=0;
function resetStable(){
  previousReadings=[];lastFrame=null;
}
function resetPreview(){
  ++previewGeneration;
  shownSeq=0;readSeq=0;lastDetection=0;liveTicks=[];
  $('speed').hidden=true;$('speed').textContent='';
  resetStable();
}
function releaseImage(){
  if(previewURL)URL.revokeObjectURL(previewURL);
  previewURL='';
}
function markLoad(){
  if(!live||paused||!nativePreview||!previewURL)return;
  const now=performance.now();
  liveTicks.push(now);
  while(liveTicks.length>2&&now-liveTicks[0]>1750)liveTicks.shift();
  if(liveTicks.length>=5&&now-liveTicks[0]>480){
    const rate=1000*(liveTicks.length-1)/(now-liveTicks[0]);
    $('speed').textContent=rate.toFixed(1)+' 帧/秒';
    $('speed').hidden=false;
  }
}
async function preview(sid){
  const turnsNow=turns,gen=previewGeneration;
  const response=await fetch('/api/device/preview',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({mode:'auto',turns:turnsNow,after:shownSeq,generation:gen})
  });
  if(!response.ok){
    const error=await response.json().catch(()=>({}));
    throw Error(error.error||'相机预览中断');
  }
  const meta=response.headers.get('X-PaperMind');
  if(!meta)throw Error('未收到预览信息，请刷新后重试');
  const data=JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(meta),c=>c.charCodeAt(0))));
  const blob=await response.blob();
  if(!live||sid!==session||paused||gen!==previewGeneration||turnsNow!==turns)return;
  const next=URL.createObjectURL(blob),old=previewURL;
  previewURL=next;
  shownSeq=data.seq;
  $('frame').dataset.seq=String(shownSeq);
  setMedia(next);
  if($('screen').open)$('mini').src=next;
  if(old)URL.revokeObjectURL(old);
  const sample=data.inference;
  const now=performance.now();
  const ageLimit=sample?.lines?.length?Math.min(2100,Math.max(850, (sample.ms||0)+450)):850;
  if(sample&&sample.seq!==readSeq&&sample.age<=ageLimit){
    // One reading can accompany several images. Only independent readings count.
    readSeq=sample.seq;lastDetection=now;
    observe(sample);
  }else if(!lastDetection){
    $('cameraHint').textContent='预览已开启，正在识别…';
  }else if(now-lastDetection>Math.max(900,ageLimit)){
    lastDetection=0;resetStable();clearRead('等待新的识别结果…');
    if($('screen').open)$('projectResult').textContent='等待新的识别结果…';
  }
}
async function stop(){
  session++;++version;
  const closing=live;
  live=false;paused=false;turns=0;nativePreview=false;resetPreview();releaseImage();
  if($('screen').open)$('screen').close();
  $('mini').removeAttribute('src');
  if(tab==='unit'){
    clearRead('开启相机，直接读取纸上的算式');stageReset();
  }
  if(closing){
    setBusy(true);
    try{await api('device/close');}catch(e){msg(e.message);}
    finally{setBusy(false);}
  }
  route();
}
function togglePause(exact=false){
  if(!live)return;
  paused=!paused;
  ++previewGeneration;
  $('speed').hidden=true;$('speed').textContent='';
  $('pause').textContent=paused?'继续预览':'定格';
  $('cameraHint').textContent=paused?'画面已定格，点击「继续预览」可读取下一题。':'正在读取…';
  if(!paused){resetPreview();clearRead('等待新算式…');return;}
  if(nativePreview&&shownSeq&&exact){
    // Match the displayed image, even if background inference is a few frames behind.
    const sid=session,gen=previewGeneration,seq=shownSeq;
    resetStable();clearRead('正在读取定格画面…');
    api('device/freeze',{seq,turns,mode:'auto'}).then(obj=>{
      if(!live||!paused||sid!==session||gen!==previewGeneration||seq!==obj.seq)return;
      lastFrame=obj;
      if(obj.found)showFrame(obj);else {clearRead(obj.issue);$('cameraHint').textContent=obj.issue;}
      showAlignment(obj);
    }).catch(e=>{
      if(live&&paused&&sid===session&&gen===previewGeneration)clearRead(e.message);
    });
  }else if(lastFrame?.found&&!cur)showFrame(lastFrame);
}
function showFrame(obj){
  acceptRead(obj,$('auto').checked);
}
function observe(obj){
  lastFrame=obj;
  mark(obj);
  if(!obj.found){
    resetStable();clearRead(obj.issue);
    if($('screen').open)$('projectResult').textContent='等待镜头读到算式';
    return;
  }
  const rows=obj.lines?.length?obj.lines:[obj];
  // Match by position as well as text, with one-to-one correspondence.
  // An unstable second line must not prevent a stable first one being reported.
  const prior=previousReadings.slice();
  const stable=rows.filter(row=>{
    const i=prior.findIndex(p=>p.text===row.text&&(!p.box||!row.box||
      (Math.abs(p.box[0]-row.box[0])<.12&&Math.abs(p.box[1]-row.box[1])<.12)));
    if(i<0)return false;
    prior.splice(i,1);return true;
  });
  previousReadings=rows;
  if(!stable.length){
    if($('screen').open)$('projectResult').textContent='等待画面稳定…';
    clearRead('等待画面稳定…');return;
  }
  if($('screen').open){
    $('projectResult').textContent=stable.map(r=>{
      const out=r.outcome;
      return out?(out.expression+' = '+out.result+(r.provisional?' · 试算':
        out.correct==null?'':out.correct?'   ✓':'   · 需订正')):
        (pretty(r.text)||'等待识别')+' · 请核对';
    }).join('\n');
  }
  showFrame({...obj,...stable[0],lines:stable});
}

async function poll(sid){
  if(!live||sid!==session)return;
  if(paused && performance.now()-lastHeartbeat>4500){
    lastHeartbeat=performance.now();
    try{await api('device/keep');}
    catch(e){if(sid===session){await stop();msg(e.message);}return;}
  }
  if(!paused){
    try{
      if(nativePreview)await preview(sid);
      else{
        const orientation=turns,gen=previewGeneration;
        const obj=await api('device/frame',{mode:'auto',turns:orientation});
        if(!live||sid!==session)return;
        if(!paused&&orientation===turns&&gen===previewGeneration){
          setMedia('data:image/jpeg;base64,'+obj.image);delete obj.image;
          if($('screen').open)$('mini').src=$('frame').src;
          observe(obj);
        }
      }
    }catch(e){
      if(sid===session){await stop();$('cameraHint').textContent=e.message;msg(e.message);}
      return;
    }
  }
  if(live&&sid===session){
    if(!paused&&nativePreview)poll(sid);
    else setTimeout(()=>poll(sid),paused?75:20);
  }
}
async function start(){
  if(tab==='photo'){$('input').click();return;}
  if(deviceBusy)return;
  setBusy(true);$('start').textContent='正在连接…';$('cameraHint').textContent='正在核对设备文件并启动摄像头…';
  const sid=++session;
  try{
    openingCamera=true;
    const device=await api('device/open');
    if(sid!==session||tab!=='unit'){await api('device/close');return;}
    if(document.hidden){await api('device/close');stageReset();return;}
    live=true;paused=false;nativePreview=!!device.livePreview;resetPreview();
    $('project').hidden=false;$('selftest').hidden=true;$('stop').hidden=false;$('pause').hidden=false;
    $('start').textContent='等待首帧…';$('cameraHint').textContent='预热中，约需 2 秒…';
    route();poll(sid);
  }catch(e){
    if(sid===session){stageReset();$('cameraHint').textContent=e.message;msg(e.message);}
  }finally{openingCamera=false;setBusy(false);if(live)$('start').disabled=true;}
}
async function selftest(){
  if(deviceBusy||live)return;
  setBusy(true);$('selftest').textContent='正在自检…';
  try{
    const data=await api('device/selftest');
    const details=data.rows.map(row=>(row.passed?'✓ ':'× ')+(row.outcome.expression||'未识别')+
      (row.outcome.answer?' = '+row.outcome.answer+'，'+(row.outcome.correct?'正确':'正确答案 '+row.outcome.result):' = '+(row.outcome.result||'?'))+
      '　·　'+row.ms+' ms');
    showInfo(data.passed?'板端自检通过':'请检查设备',[
      'UnitV2 直接识别 4 张无标记的合成算式图。自检不启用摄像头。',...details,
      'OpenCV '+data.info.cv+'　·　版本 '+data.info.revision]);
  }catch(e){msg(e.message);$('cameraHint').textContent=e.message;}
  finally{setBusy(false);$('selftest').textContent='板端自检';route();}
}


let original=null,imageRequest=0;
function displayPhoto(){
  if(!original||tab!=='photo')return;
  const img=original,ratio=Math.min(1,1600/Math.max(img.width,img.height));
  const c=document.createElement('canvas');c.width=Math.round((turns%2?img.height:img.width)*ratio);
  c.height=Math.round((turns%2?img.width:img.height)*ratio);
  const ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);
  ctx.translate(c.width/2,c.height/2);ctx.rotate(turns*Math.PI/2);
  ctx.drawImage(img,-img.width*ratio/2,-img.height*ratio/2,img.width*ratio,img.height*ratio);
  const data=c.toDataURL('image/jpeg',.95);
  photo=data.split(',')[1];
  setMedia(data);$('choose').hidden=false;clearRead('正在识别照片…');run('auto',false);
}
async function importPhoto(src){
  const img=new Image();img.src=src;
  const ticket=++imageRequest;
  try{
    await img.decode();if(tab!=='photo'||ticket!==imageRequest)return;
    original=img;turns=0;displayPhoto();
  }catch{
    if(tab==='photo'&&ticket===imageRequest){
      ++version;original=null;photo='';stageReset();
      clearRead('无法读取这张图片，请使用 JPG 或 PNG。');
      msg('无法读取这张图片，请使用 JPG 或 PNG。');
    }
  }
  finally{if(src.startsWith('blob:'))URL.revokeObjectURL(src);}
}
function rotate(){
  turns=(turns+1)%4;
  if(tab==='photo'){displayPhoto();return;}
  if(paused)togglePause();
  resetPreview();clearRead('旋转中…');
}
function switchTab(next){
  if(tab===next)return;
  if(live||tab==='unit')stop();
  clearTimeout(padTimer);++version;++imageRequest;
  if(tab==='pad')savedPadReading=padReading();
  tab=next;photo='';original=null;turns=0;$('boardSwitch').hidden=tab!=='pad';
  for(const b of all('[data-tab]'))b.classList.toggle('active',b.dataset.tab===tab);
  $('pad').hidden=tab!=='pad';$('capture').hidden=tab==='pad';$('autobox').style.visibility=tab==='photo'?'hidden':'visible';
  clearRead(tab==='unit'?'开启相机，直接读取纸上的算式':'选择照片开始识别');
  stageReset();
  if(tab==='pad'){
    if(restorePadReading(savedPadReading))return;
    if(!penLines.length&&!undoStack.length&&strokes)loadExample('change',true);
    else if(penLines.length)run('auto',false);else clearRead();
  }
}
function drawScreen(idx){
  const canvas=$('pagePreview'),ctx=canvas.getContext('2d');
  if(idx===-1&&!penLines.length){$('projectResult').textContent='请先在手写板写下算式';return;}
  ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);
  if(idx<0)ctx.drawImage(inkpad,0,(canvas.height-inkpad.height)/2);
  else draw(ctx,word(['12-7','12+7','128+36*2','12*8=86'][idx],canvas.width,canvas.height));
  resetStable();$('projectResult').textContent='等待板端识别…';
}
function openScreen(){
  if(paused)togglePause();
  trial=0;$('screen').showModal();drawScreen(0);
}
function init(){
  $('frame').addEventListener('load',markLoad);
  $('frame').addEventListener('load',fitMarkers);
  new ResizeObserver(fitMarkers).observe($('frame'));
  makePad();renderRecords();stageReset();clearRead('开启相机，直接读取纸上的算式');route();setInterval(route,15000);
  $('help').onclick=showHelp;
  $('route').onclick=()=>switchTab('unit');
  $('revise').onclick=edit;$('reviewForm').onsubmit=confirmEdit;
  $('cancelEdit').onclick=()=>$('editDialog').close();
  for(const button of all('[data-tab]'))button.onclick=()=>switchTab(button.dataset.tab);
  for(const button of all('.close'))button.onclick=()=>button.closest('dialog').close();
  $('calculate').onclick=()=>run('calculate');
  $('check').onclick=()=>run('check');
  $('auto').onchange=()=>{
    if($('auto').checked&&tab==='pad'){
      if(problems.length){hideAnswers=false;renderCurrent();}
      else run('auto',false);
    }
    if(tab==='unit'&&paused&&problems.length){hideAnswers=!$('auto').checked;renderCurrent();}
  };
  $('onBoard').onchange=()=>{
    if(!$('onBoard').checked)api('device/close').catch(()=>{});
    clearRead('正在识别…');run('auto',false);
  };
  $('tryProject').onclick=async()=>{await start();if(live)openScreen();};
  $('project').onclick=openScreen;$('nextTrial').onclick=()=>{trial=(trial+1)%4;drawScreen(trial);};
  $('myWriting').onclick=()=>drawScreen(-1);$('stopTrial').onclick=stop;
  $('screen').onclose=()=>{$('mini').removeAttribute('src');};
  $('start').onclick=start;$('stop').onclick=stop;$('pause').onclick=()=>togglePause(true);
  $('rotate').onclick=rotate;
  $('selftest').onclick=selftest;$('choose').onclick=()=>$('input').click();
  $('imageDemo').onclick=()=>importPhoto('/order.jpg');
  $('multiDemo').onclick=()=>importPhoto('/multi.jpg');
  function openFile(file){
    if(!file||!file.type.startsWith('image/')){msg('请使用图片文件');return;}
    switchTab('photo');importPhoto(URL.createObjectURL(file));
  }
  $('input').onchange=e=>{if(e.target.files[0])openFile(e.target.files[0]);e.target.value='';};
  document.addEventListener('dragover',e=>e.preventDefault());
  document.addEventListener('drop',e=>{e.preventDefault();openFile(e.dataTransfer?.files?.[0]);});
  document.addEventListener('paste',e=>{if(e.clipboardData?.files.length&&!document.querySelector('dialog[open]')){
    e.preventDefault();openFile(e.clipboardData.files[0]);
  }});
  $('clear').onclick=()=>{clearTimeout(padTimer);++version;snapshot();resetPad();clearRead();};
  $('eraser').onclick=()=>eraser($('eraser').getAttribute('aria-pressed')!=='true');
  $('undo').onclick=()=>{
    if(!undoStack.length)return;
    const before=undoStack.pop();
    penLines=before.lines;demo=before.demo;paint();
    updateHint();$('undo').disabled=!undoStack.length;
    if(!restorePadReading(before.reading)){clearRead();deferRead();}
  };
  $('exampleMenu').onclick=()=>{
    $('examples').hidden=!$('examples').hidden;
    $('exampleMenu').setAttribute('aria-expanded',String(!$('examples').hidden));
  };
  for(const b of all('[data-eg]'))b.onclick=()=>{
    loadExample(b.dataset.eg);$('examples').hidden=true;$('exampleMenu').setAttribute('aria-expanded','false');
  };
  $('emptyHistory').onclick=()=>{
    if(confirm('清空此浏览器中保存的全部计算记录？')){historyList=[];storeRecords();}
  };
  $('filter').onclick=()=>{filter=!filter;$('filter').setAttribute('aria-pressed',String(filter));renderRecords();};
  document.addEventListener('click',e=>{
    if(!e.target.closest('.examples')){$('examples').hidden=true;$('exampleMenu').setAttribute('aria-expanded','false');}
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'){eraser(false);$('examples').hidden=true;}
    if(tab==='pad'&&e.ctrlKey&&e.key==='z'&&!document.querySelector('dialog[open]')){e.preventDefault();$('undo').click();}
  });
  window.addEventListener('pagehide',()=>{
    releaseImage();
    if(live||openingCamera)fetch('/api/device/close',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{});
  });
  window.addEventListener('visibilitychange',()=>{if(document.hidden&&live)stop();});
  fetch('/strokes.json').then(resp=>resp.json()).then(s=>{
    strokes=s;strokes['=']=[[[21,43],[54,41],[90,40]],[[20,69],[56,67],[87,65]]];
    draw($('paperExample').getContext('2d'),word('12+7=19',560,130));
    if(tab==='pad'&&!undoStack.length&&!penLines.length)loadExample('change',true);
  }).catch(()=>msg('示例加载失败，仍可直接书写'));
}
init();
