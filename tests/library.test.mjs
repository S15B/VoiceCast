import test from 'node:test'
import assert from 'node:assert/strict'
import {catalog, readFiles} from '../app/static/library.mjs'

test('Части рассказа идут по порядку, архивы не смешиваются', ()=>{
  const items=['10-1-ending.mp3','2-2-story-chast2.mp3','2-1-story-chast1.mp3']
    .map(path=>({path,source:'Том 1'}))
  const groups=catalog([...items,{...items[0],source:'Том 2'}])
  assert.equal(groups.length,3)
  assert.deepEqual(groups[0].tracks.map(t=>t.part),['1','2'])
  assert.equal(groups[2].source,'Том 2')
})

test('Оглавление читается без распаковки, посторонние файлы пропускаются',async()=>{
  let calls=0
  class ZipReader {
    async getEntries(){
      return ['Каталог/Глава 2.mp3','note.txt','__MACOSX/._test.mp3'].map(filename=>({
        filename,uncompressedSize:4,async getData(output){
          calls++
          const writer=output.getWriter()
          await writer.write(new TextEncoder().encode('test'))
          await writer.close()
        }
      }))
    }
  }
  const api={ZipReader,BlobReader:class {}}
  const tracks=await readFiles(new File([],'Книга.zip'),api)
  assert.equal(tracks.length,1)
  assert.equal(calls,0)
  const file=await tracks[0].open(new AbortController().signal)
  assert.equal(await file.text(),'test')
  assert.equal(calls,1)
})
