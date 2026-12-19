const audio=/\.(mp3|wav|flac)$/i
const order=new Intl.Collator('ru',{numeric:true,sensitivity:'base'})
const titles={
  'demon-v-shkatulke':'Демон в шкатулке', 'velikaya-okhota':'Великая охота',
  'rycar-i-vedma':'Рыцарь и ведьма', 'khlebnyi-golem':'Хлебный голем',
  'dolg-palacha':'Долг палача', 'khaltrekarok-idet-v-gosti':'Халтрекарок идёт в гости',
  'grebni':'Гребни', 'lyubov-velikana':'Любовь великана', 'princ-elfov':'Принц эльфов',
  'tri-gokherrima':'Три гохеррима', 'temnyi-gospodin':'Тёмный господин'
}

export function catalog(items){
  const groups=new Map()
  for(const item of [...items].sort((a,b)=>order.compare(a.source,b.source)||order.compare(a.path,b.path))){
    const path=item.path.split('/')
    const stem=path.pop().replace(audio,'')
    const match=stem.match(/^(\d+)-(\d+)-(.+?)(?:-chast-?\d+)?$/i)
    const folder=path.join(' / ')
    const title=match ? titles[match[3]] || match[3].replaceAll('-',' ') : folder || item.source
    const key=JSON.stringify([item.source,folder,match?.[1],title])
    if(!groups.has(key)) groups.set(key,{title,source:item.source,folder,tracks:[]})
    groups.get(key).tracks.push({...item,part:match?.[2],label:match?'Часть '+match[2]:stem})
  }
  return [...groups.values()]
}

export async function readFiles(file,api=globalThis.zip,source=file.name){
  if(audio.test(file.name)) return [{path:file.name,source:'Аудиофайлы',open:()=>file}]
  if(!/\.zip$/i.test(file.name)) throw Error('Поддерживаются ZIP, MP3, WAV и FLAC.')
  const reader=new api.ZipReader(new api.BlobReader(file),{useWebWorkers:false})
  const entries=await reader.getEntries()
  const tracks=[]
  for(const entry of entries){
    const path=entry.filename.replaceAll('\\','/')
    if(entry.directory || !audio.test(path) || /(^|\/)(__MACOSX\/|\._)/.test(path)) continue
    tracks.push({source,path,async open(signal,onprogress){
      if(entry.encrypted) throw Error('Выберите архив без пароля.')
      const limit=512*1024**2
      if(entry.uncompressedSize>limit) throw Error('Часть больше 512 МБ. Откройте её отдельным файлом.')
      const chunks=[]
      let size=0
      const output=new WritableStream({write(chunk){
        size+=chunk.length
        if(size>limit || size>entry.uncompressedSize) throw Error('Неверный размер записи.')
        chunks.push(chunk)
      }})
      await entry.getData(output,{signal,onprogress,checkSignature:true})
      signal.throwIfAborted()
      const type={mp3:'audio/mpeg',wav:'audio/wav',flac:'audio/flac'}[path.split('.').pop().toLowerCase()]
      return new File(chunks,path.split('/').pop(),{type})
    }})
  }
  if(!tracks.length) throw Error('В архиве нет MP3, WAV или FLAC.')
  return tracks
}
