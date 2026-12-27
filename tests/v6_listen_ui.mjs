import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'
const source = readFileSync(process.argv[2], 'utf8')
const script = source.split('<script>')[1].split('</script>')[0]
new vm.Script(script)
const state = vm.runInNewContext(script.slice(0, script.indexOf('const el='))+';review')({
  study:'frozen', seed:42,
  pairs:[{id:'101/usa', reference:'never export', choices:['p','q']},{id:'9/india', pcm:'never export'}],
})
assert.equal(state.record(0,'A'),false)
state.seen[0].add(0)
assert.equal(state.record(0,'B'),false)
state.seen[0].add(1)
assert.equal(state.record(0,'wrong'),false)
assert.equal(state.record(0,'B'),true)
assert.equal(state.record(0,'A'),false)
assert.equal(state.record(1,'skip'),true)
state.seen[1].add(0)
state.seen[1].add(1)
assert.equal(state.record(1,'A'),false)
assert.equal(state.record(45,'skip'),false)
assert.deepEqual(JSON.parse(JSON.stringify(state.save())),{
  study:'frozen',seed:42,ratings:[{id:'101/usa',value:'B'},{id:'9/india',value:'skip'}],
})
