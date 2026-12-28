import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'

class Element {
  constructor(tag) {
    this.tag = tag
    this.attrs = {}
    this.children = []
    this.dataset = {}
    this.style = {}
    this.value = ''
  }
  replaceChildren(...children) { this.children = children }
  append(...children) { this.children.push(...children) }
  setAttribute(name, val) { this.attrs[name] = String(val) }
  focus() { this.active = true }
}

const ids = {}
const document = {
  getElementById(id) { return ids[id] ??= new Element(id) },
  createElement(tag) { return new Element(tag) }
}
const page = fs.readFileSync(process.argv[2], 'utf8')
const code = page.split('<script>')[1].split('</script>')[0]
const listeners = {}
const location = {hash: '#scale_review/2'}
const history = {
  replaceState(_, title, hash) {
    location.hash = hash
  }
}
const state = {document, location, history, addEventListener(event, fn) {listeners[event] = fn}}
vm.runInNewContext(code, state)
const data = vm.runInNewContext('panels', state)
const active = el => el.children.filter(button => button.attrs['aria-pressed'] === 'true')
const search = value => {
  ids.query.value = value
  ids.query.oninput()
}
const reviewed = data.find(p => p.id === 'scale_review')
assert.equal(ids.groups.value, reviewed.group)
assert.deepEqual(active(ids.metrics).map(b=>b.textContent), [reviewed.metrics[2]])
ids.metrics.children[0].onclick()
assert.equal(location.hash, '#scale_review')
search('Russian')
location.hash = '#russian_probe/1'
listeners.hashchange()
assert.equal(ids.groups.value, 'Russian')
assert.equal(ids.query.value, '')
assert(ids.results.hidden)
assert.deepEqual(active(ids.metrics).map(b=>b.textContent), ['Mean recall ↑'])
for (const hash of ['#russian_probe/0.5', '#russian_probe/1000','#russian_probe/1/more', '#russian_probe/-1']) {
  location.hash = hash
  listeners.hashchange()
  assert.deepEqual(active(ids.metrics).map(b=>b.textContent), ['Accuracy ↑'])
}
const original = history.replaceState
history.replaceState = () => {throw Object.assign(new Error('sandbox'), {name:'SecurityError'})}
ids.metrics.children[1].onclick()
assert.deepEqual(active(ids.metrics).map(b=>b.textContent), ['Mean recall ↑'])
history.replaceState = original
location.hash = '#bad%ZZ'
listeners.hashchange()
assert.equal(active(ids.quick)[0].textContent, 'Spoken answers')
const groupNames = new Set(data.map(p => p.group))
assert.equal(ids.groups.children.length, groupNames.size)
assert.equal(typeof ids.groups.onchange, 'function')
for (const option of ids.groups.children) {
  ids.groups.value = option.value
  ids.groups.onchange()
  const choices = ids.tasks.children.filter(x => !x.hidden)
  assert.equal(choices.length, data.filter(p => p.group === option.value).length)
  assert.equal(choices[0].attrs['aria-pressed'], 'true')
  assert.equal(ids.groups.value, option.value)
}
for (const item of [...ids.quick.children]) {
  item.onclick()
  assert.equal(active(ids.quick)[0].textContent, item.textContent)
}
search('  raVDess  actor   ')
assert(!ids.results.hidden)
assert(ids.matches.children.length > 0)
assert(ids.matches.children.length < data.length)
assert(ids.matches.children.some(b => b.textContent.includes('Width')))
search('  impossibleword54847  ')
assert.equal(ids.matches.children.length, 0)
assert(ids.found.textContent.includes('0'))
ids.query.onkeydown({key: 'Enter', preventDefault() {}})
ids.query.onkeydown({key: 'Escape', preventDefault() {}})
assert.equal(ids.results.hidden, true)
assert.equal(ids.query.value, '')
search('width_paper_speaker')
assert.equal(ids.matches.children.length, 1)
ids.query.onkeydown({key: 'Enter', preventDefault() {}})
assert.equal(ids.groups.value, 'Width')
assert.equal(ids.query.value, '')
assert(ids.results.hidden)
assert.deepEqual(active(ids.tasks).map(b => b.textContent), ['RAV · actors'])
search('voicebench')
assert(ids.matches.children.some(b => b.textContent.includes('Recorded calls')))
ids.matches.children.find(b => b.textContent.includes('Recorded calls')).onclick()
assert.equal(ids.groups.value, 'Recorded calls')
assert(ids.results.hidden)
let charts = 0
let clicks = 0
for (const [i, panel] of data.entries()) {
  ids.tasks.children[i].onclick()
  assert.equal(ids.groups.value, panel.group)
  assert.equal(data.length, ids.tasks.children.length)
  assert.equal(ids.metrics.children.length, panel.metrics.length)
  assert.deepEqual(active(ids.tasks).map(b => b.textContent), [panel.label])
  for (let m = 0; m < panel.metrics.length; m++) {
    ids.metrics.children[m].onclick()
    assert.equal(ids.chart.children.length, panel.rows.filter(row => row.values[m] !== null).length)
    assert(ids.chart.children.length > 0)
    assert.deepEqual(active(ids.metrics).map(b => b.textContent), [panel.metrics[m]])
    for (const row of ids.chart.children) {
      row.onclick()
      assert.equal(row.attrs['aria-pressed'], 'true')
      assert(!/undefined|null|NaN/.test(ids.detail.textContent))
      for (const mark of row.children[1].children) {
        assert(parseFloat(mark.style.left) >= -0.001 && parseFloat(mark.style.left) <= 100.001)
      }
      clicks++
    }
    charts++
  }
}
console.log('groups', groupNames.size, 'panels', data.length, 'charts', charts, 'rows', clicks)
