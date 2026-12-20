import {roleLabel} from './roles.mjs'
import {catalog,readFiles} from './library.mjs'
import {Input, BlobSource, ALL_FORMATS, AudioBufferSink} from './vendor/mediabunny.min.mjs'
import {clock,segment,wav,excerpt,intervalText} from './clip.mjs?v=2'

const $ = id=>document.getElementById(id)
const audio=$('audio'), seek=$('seek')
let generation=0, book, timer, request, selection, opening, active, groups=[]
const cache=new Map()
const error = message => {
  $('error').hidden = !message
  $('error').textContent = message
}

// Разворот книги на обложке.
$('pages').setAttribute('d',Array.from({length:16},(_,i)=>
  [1,-1].map(d=>'M120 159 Q'+(120+d*(32-i*2))+' '+(118-i*5)+' '+(120+d*(108-i*6))+' '+(143-i*8)).join('')
).join(''))

function waveform(samples){
  const ctx=document.querySelector('canvas').getContext('2d')
  ctx.clearRect(0,0,360,100)
  if(!samples) return
  const peaks=Array.from({length:90},(_,i)=>{
    let peak=0
    for(const v of samples.subarray(i*samples.length/90,(i+1)*samples.length/90))
      peak=Math.max(peak,Math.abs(v))
    return peak
  })
  const max=Math.max(...peaks)
  ctx.fillStyle='#233ead'
  peaks.forEach((v,i)=>{
    const h=Math.max(2,94*v/max)
    ctx.fillRect(i*4,50-h/2,2,h)
  })
}

function showRanking(data){
  const candidates=data.actors.slice(0,5)
  const percentages=data.model!=='ridge' || candidates[0].probability!=null
  const format=new Intl.NumberFormat('ru-RU',percentages
    ? {style:'percent',maximumFractionDigits:1}
    : {minimumFractionDigits:3,maximumFractionDigits:3})
  const list=$('candidates')
  const group=document.createElement('ol')
  const append=(name,value)=>{
    const row=document.createElement('li')
    const score=document.createElement('span')
    score.textContent=percentages && value>0 && value<0.0005 ? '< 0,1 %' : format.format(value)
    row.append(score,name)
    group.append(row)
  }
  let remaining=1
  for(const entry of candidates){
    const value=entry.probability ?? entry.score
    remaining-=value
    append(entry.name,value)
  }
  if(percentages && remaining>1e-8) append('Остальные актёры',remaining)
  list.replaceChildren(group)
  $('legend').textContent=percentages
    ? 'Оценки среди всех актёров модели.'
    : 'Для этих весов доступны только баллы Ridge. Чем выше балл, тем ближе голос.'
  $('ranking').hidden=false
}

function show(data,message=''){
  $('results').replaceChildren()
  $('ranking').hidden=true
  $('note').textContent=message
  $('mode').textContent='Кто говорит'
  if(!data) return waveform()
  const [first]=data.actors
  const name=document.createElement('b')
  name.textContent=first.name
  $('results').append(name)
  if(typeof data.is_new_role==='boolean'){
    const badge=document.createElement('span')
    badge.className=data.is_new_role ? 'novelty new' : 'novelty'
    badge.textContent=data.is_new_role ? 'Вероятно, новая роль' : 'Похоже на знакомую роль'
    badge.title='Модель сравнивает голос с примерами ролей из обучения. Имя персонажа берётся из справочника.'
    $('results').append(badge)
  }
  const label=roleLabel(first.name,active?.path)
  if(label){
    const role=document.createElement('span')
    role.textContent='Справочник · '+label
    $('results').append(role)
  }
  $('mode').textContent='Вероятный актёр'
  showRanking(data)
}

async function analyze(target,source){
  const controller=request=new AbortController()
  const signal=controller.signal
  try{
    const {samples,rate}=await excerpt(source,target.start,target.end,signal)
    if(target!==selection) return
    const response=await fetch('/api/analyze',{method:'POST',body:wav(samples,rate),signal})
    const data=await response.json()
    if(target!==selection) return
    if(!response.ok) throw Error(data.detail)
    target.data=data
    target.samples=samples
    cache.set(target.start,target)
    if(cache.size>24) cache.delete(cache.keys().next().value)
    present(target)
  }catch(e){
    if(target===selection && !signal.aborted){
      present(target,e.name==='Error'?e.message:'Не удалось разобрать фрагмент. Проверьте формат и локальный сервер.')
    }
  }
}

function inspect(t,delay=120,playing=false){
  if(!book) return
  const [start,end]=segment(t,book.duration)
  if(selection?.start===start) return
  if(playing && selection?.pending) return
  clearTimeout(timer)
  request?.abort()
  const continuous=playing &&
    selection?.data && Math.abs(start-selection.start)<=1
  selection=cache.get(start) || {start,end}
  if(selection.data) return present(selection)
  if(!continuous) present(selection,'Определяем голос…')
  const target=selection, source=book
  target.pending=true
  timer=setTimeout(()=>analyze(target,source).finally(()=>{target.pending=false}),delay)
}

function present(target,message){
  $('interval').textContent=intervalText(target.start,target.end)
  show(target.data,message)
  waveform(target.samples)
}

function follow(){
  if(!book) return
  seek.value=audio.currentTime
  $('current').textContent=clock(audio.currentTime)
  seek.setAttribute('aria-valuetext',clock(audio.currentTime))
  seek.style.setProperty('--progress',audio.currentTime/book.duration*100+'%')
  if(!audio.paused && !audio.seeking) inspect(audio.currentTime,0,true)
}

function jump(t){
  if(!book) return
  audio.currentTime=Math.max(0,Math.min(t,book.duration))
  inspect(audio.currentTime)
  follow()
}

function button(){
  const playing=!audio.paused
  $('go').querySelector('use').setAttribute('href',playing?'#pause':'#play')
  $('go').title=playing?'Пауза':'Воспроизвести'
  $('go').setAttribute('aria-label',$('go').title)
  for(const item of [seek,$('go'),$('back'),$('next')]) item.disabled=!book
}

async function load(track,group){
  active=track
  render()
  opening?.abort()
  opening=new AbortController()
  const {signal}=opening
  const token=++generation
  clearTimeout(timer)
  request?.abort()
  audio.pause()
  audio.onloadedmetadata=audio.onerror=null
  URL.revokeObjectURL(audio.src)
  audio.removeAttribute('src')
  audio.load()
  book?.input.dispose()
  book=selection=null
  seek.style.removeProperty("--progress")
  cache.clear()
  $('hover').hidden=true
  $('interval').textContent=$('meta').textContent=$('mode').textContent=''
  $('end').textContent=$('current').textContent=clock(0)
  seek.value=0
  button()
  show(null)
  error('')
  $('name').textContent='Открываем запись…'
  $('section').textContent=group.title
  let input
  try{
    const blob=await track.open(signal,(n,total)=>{
      if(!signal.aborted && total) $('meta').textContent='Чтение части · '+Math.round(n/total*100)+' %'
    })
    if(token!==generation) return
    await new Promise((resolve,reject)=>{
      signal.addEventListener('abort',()=>reject(signal.reason),{once:true})
      audio.onloadedmetadata=resolve
      audio.onerror=()=>reject(Error('Браузер не может открыть запись.'))
      audio.src=URL.createObjectURL(blob)
    })
    if(token!==generation) return
    const duration=audio.duration
    if(!Number.isFinite(duration) || duration<1) throw Error('Нужна запись длиной от одной секунды.')
    input=new Input({source:new BlobSource(blob),formats:ALL_FORMATS})
    const stream=await input.getPrimaryAudioTrack()
    if(!stream || !await stream.canDecode()) throw Error('Для этой записи нужен браузер с поддержкой аудиокодека.')
    const [origin,rate,channels]=await Promise.all([
      stream.getFirstTimestamp(),stream.getSampleRate(),stream.getNumberOfChannels()
    ])
    if(token!==generation) return input.dispose()
    book={input,duration,origin,sink:new AudioBufferSink(stream)}
    $('name').textContent=track.part?group.title:track.label
    $('section').textContent=track.part?track.label:group.title
    const format=blob.name.split('.').pop().toUpperCase()
    const layout=channels===1?'моно':channels===2?'стерео':channels+' кан.'
    $('meta').textContent=[format,(rate/1000).toLocaleString('ru-RU')+' кГц',layout].join(', ')
    $('name').title=$('name').textContent
    $('end').textContent=clock(duration)
    seek.max=duration
    button()
    follow()
    inspect(0,0)
  }catch(e){
    input?.dispose()
    if(token!==generation) return
    $('name').textContent='Откройте аудиокнигу'
    $('meta').textContent=''
    error(e.message)
  }
}

$('go').onclick=async()=>{
  if(!audio.paused) return audio.pause()
  try{await audio.play()}catch{error('Не удалось воспроизвести файл.')}
}
audio.onplay=audio.onpause=button
audio.ontimeupdate=follow
$('back').onclick=()=>jump(audio.currentTime-10)
$('next').onclick=()=>jump(audio.currentTime+10)
seek.oninput=()=>jump(Number(seek.value))
seek.onkeydown=e=>{
  if(['ArrowRight','ArrowLeft'].includes(e.key)){
    e.preventDefault()
    jump(audio.currentTime+(e.key==='ArrowRight'?1:-1))
  }
}
seek.onpointermove=e=>{
  if(!book || e.pointerType!=='mouse') return
  const width=seek.clientWidth
  const ratio=Math.max(0,Math.min(1,(e.offsetX-8)/(width-16)))
  const t=ratio*book.duration
  $('hover').hidden=false
  $('hover').textContent=clock(t)
  $('hover').style.left=Math.min(width-36,Math.max(36,e.offsetX))+'px'

}
seek.onpointerleave=()=>{$('hover').hidden=true}

function render(){
  const list=$('list')
  const scroll=list.scrollTop
  const expanded=new Set([...list.querySelectorAll('details[open]')].map(el=>el.group))
  list.replaceChildren()
  const normalize=text=>text.toLowerCase().replaceAll('ё','е')
  const query=normalize($('search').value.trim())
  let source
  for(const group of groups){
    const tracks=group.tracks.filter(t=>normalize([group.title,t.path,t.label,t.source].join(' ')).includes(query))
    if(!tracks.length) continue
    if(source!==group.source && group.title!==group.source){
      const heading=document.createElement('small')
      source=heading.textContent=group.source
      list.append(heading)
    }
    const block=document.createElement('details')
    block.group=group
    block.open=!!query || expanded.has(group) || tracks.includes(active) || groups.length===1
    const title=document.createElement('summary')
    title.textContent=group.title
    block.append(title)
    for(const track of tracks){
      const button=document.createElement('button')
      button.textContent=track.label
      button.title=track.path
      button.classList.toggle('active',track===active)
      button.onclick=()=>load(track,group)
      block.append(button)
    }
    list.append(block)
  }
  if(!list.children.length) list.textContent='Ничего не найдено'
  list.scrollTop=scroll
}

const items=[],sources=new Set()
let importing=false
async function add(files){
  if(importing || !files.length) return
  importing=$('choose').disabled=true
  const errors=[]
  const start=items.length
  try{
    for(const file of files){
      $('notice').textContent='Читаем оглавление…'
      let source=file.name
      for(let i=2;sources.has(source);i++) source=file.name+' ('+i+')'
      try{
        const tracks=await readFiles(file,window.zip,source)
        sources.add(source)
        for(const track of tracks) items.push(track)
      }catch(e){errors.push(file.name+' — '+e.message)}
    }
    if(items.length===start) return
    groups=catalog(items)
    $('search').hidden=false
    $('search').value=''
    $('count').textContent=items.length+' шт.'
    if(!start) load(groups[0].tracks[0],groups[0])
    else{
      active=groups.flatMap(g=>g.tracks).find(t=>t.open===active.open)
      render()
    }
  }finally{
    importing=$('choose').disabled=false
    $('notice').textContent=errors.join('\n')
  }
}

$('search').oninput=render
$('choose').onclick=()=>$('file').click()
$('file').onchange=e=>{
  add([...e.target.files])
  e.target.value=''
}
window.ondragover=e=>{e.preventDefault();$('drop').classList.add('over')}
window.ondragleave=()=>$('drop').classList.remove('over')
window.ondrop=e=>{
  e.preventDefault()
  $('drop').classList.remove('over')
  add([...e.dataTransfer.files])
}

fetch('/api/status').then(r=>r.json()).then(data=>{
  $('status').textContent='Локально · ECAPA + SupCon + Ridge · актёров: '+data.actor_count
}).catch(()=>error('Перезапустите VoiceCast и обновите страницу.'))
