import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {roleLabel} from '../app/static/roles.mjs'

test('Роль зависит от части книги и актёра',()=>{
  assert.equal(roleLabel('Наташа Белкина','Том/1-2-demon-v-shkatulke-chast2.MP3'),'Роль в этой части · Вишья')
  assert.equal(roleLabel('Наташа Белкина','2-1-velikaya-okhota-chast1.mp3'),'Роль в этой части · Лахджа')
  assert.match(roleLabel('Наташа Белкина','test.wav'),/^Известные роли · /)
  assert.equal(roleLabel('Неизвестный','test.wav'),'')
})

test('Рейтинг раскрыт изначально',()=>{
  const html=readFileSync(new URL('../app/static/index.html',import.meta.url),'utf8')
  assert.match(html,/<details id="ranking"[^>]*\bopen\b/)
})
