export function clock(t) {
  return [Math.floor(t/3600), Math.floor(t/60)%60, Math.floor(t)%60]
    .map(x=>String(x).padStart(2,'0')).join(':')
}

export function intervalText(start,end) {
  return clock(start)+' – '+clock(end)
}

export function segment(t,duration) {
  const size=Math.min(5,duration)
  const start=Math.min(duration-size,Math.max(0,Math.round(t)-size/2))
  return [start,start+size]
}

export function wav(samples,rate) {
  const bytes=new ArrayBuffer(44+2*samples.length)
  const view=new DataView(bytes)
  const header=(pos,str)=>[...str].forEach((letter,i)=>view.setUint8(pos+i,letter.charCodeAt(0)))
  header(0,'RIFF')
  header(8,'WAVEfmt ')
  header(36,'data')
  for(const [offset,value] of [[4,bytes.byteLength-8],[16,16],[24,rate],[28,rate*2],[40,bytes.byteLength-44]])
    view.setUint32(offset,value,true)
  for(const [offset,value] of [[20,1],[22,1],[32,2],[34,16]]) view.setUint16(offset,value,true)
  samples.forEach((v,i)=>view.setInt16(44+2*i,Math.round(Math.max(-1,Math.min(v,1))*32767),true))
  return bytes
}

export async function excerpt(book,start,end,signal) {
  const from=book.origin+start
  let samples,rate
  // Запас перед границей нужен для декодирования зависимых кадров MP3.
  for await (const {buffer,timestamp} of book.sink.buffers(Math.max(book.origin,from-.25),book.origin+end)){
    signal.throwIfAborted()
    rate=buffer.sampleRate
    samples ??= new Float32Array(Math.round((end-start)*rate))
    const offset=Math.round((timestamp-from)*rate)
    const limit=Math.min(buffer.length,samples.length-offset)
    for(let ch=0;ch<buffer.numberOfChannels;ch++){
      const channel=buffer.getChannelData(ch)
      for(let i=Math.max(0,-offset);i<limit;i++) samples[offset+i]+=channel[i]/buffer.numberOfChannels
    }
  }
  if(!samples) throw Error('Нет звука в этом фрагменте. Выберите другую позицию.')
  if(samples.every(v=>Math.abs(v)<1/65536))
    throw Error('В этом фрагменте тишина. Выберите другой момент книги.')
  return {samples,rate}
}
