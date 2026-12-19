import test from 'node:test'
import assert from 'node:assert/strict'
import { segment, clock, wav, excerpt, intervalText } from '../app/static/clip.mjs'

test('Конец интервала не выходит за время на шкале MP3', () => {
  const [start,end]=segment(3112.8,3112.8)
  assert.equal(intervalText(start,end),'00:51:47 – 00:51:52')
})

test('Тишина в конце MP3 отличается от ошибки декодирования', async () => {
  const buffer={sampleRate:44100, length:220500, numberOfChannels:2,
    getChannelData:()=>new Float32Array(220500)}
  const sink={async *buffers(){yield {timestamp:3107,buffer}}}
  await assert.rejects(excerpt({origin:0,sink},3107,3112,new AbortController().signal),/тишина/)
})

test('Время и границы фрагмента многочасовой книги', () => {
  assert.equal(clock(7384), '02:03:04')
  assert.deepEqual(segment(0, 9000), [0,5])
  assert.deepEqual(segment(7384, 9000), [7381.5,7386.5])
  assert.deepEqual(segment(8999, 9000), [8995,9000])
  assert.deepEqual(segment(2, 3.25), [0,3.25])
})

test('Передаётся короткий монофрагмент PCM', () => {
  const view = new DataView(wav(new Float32Array(80000),16000))
  assert.equal(view.byteLength,160044)
  assert.equal(view.getUint32(24,true),16000)
  assert.equal(view.getUint16(22,true),1)
  assert.equal(view.getUint32(40,true),160000)
})
