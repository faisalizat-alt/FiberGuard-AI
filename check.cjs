const fs=require('node:fs'),assert=require('node:assert/strict')
const fields={cut:{value:50},shift:{value:0},scope:{selectedIndex:0},search:{value:''}}
const document={getElementById:k=>fields[k]??={classList:{toggle(){}}}}
eval(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]+
`
assert.equal(filtered.length,1500)
assert.deepEqual(scores(r=>r.prob>=.5),D.report.model)
for(let r of rows)assert(Math.abs(calc(r.x).p-r.prob)<1e-10)
fields.scope.selectedIndex=1;filter();assert.equal(filtered.length,189)
fields.cut.value=80;reset();assert(filtered.every(r=>r.prob>=.8))
fields.actual.checked=true;detail();assert(fields.outcome.textContent.includes('Actual low'))
fields.shift.value=-1;scenario();assert(fields.result.innerHTML.includes('Scenario only'))
tab(true);assert(fields.overview.hidden)
console.log('All 1,500 scores match. Count, filter, threshold, outcome, scenario and tab checks passed.')
`)
