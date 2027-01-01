// The iron loss of a result: the sums the plots show, and the file the tools read.
const test = require('node:test'), assert = require('node:assert/strict'), vm = require('node:vm');
const { declarations } = require('./helpers/ui-source.cjs');
const context = vm.createContext({});
vm.runInContext(declarations('lossByHarmonic'), context);
const plain = value => JSON.parse(JSON.stringify(value));

test('the loss by harmonic adds the materials, whatever their names hold', () => {
    const csv = 'material,harmonic,frequency_Hz,amplitude_T,hysteresis_W_per_m,eddy_W_per_m\r\ncore,1,50,1.2,3,1\r\ncore,3,150,0.1,0.5,0.25\r\n"tooth, upper",1,50,1.5,2,1\r\n"tooth, upper",3,150,0,0,0\r\n';
    assert.deepEqual(plain(context.lossByHarmonic(csv)), [{ harmonic: 1, frequency: 50, hysteresis: 5, eddy: 2 }, { harmonic: 3, frequency: 150, hysteresis: .5, eddy: .25 }]);
    assert.deepEqual(plain(context.lossByHarmonic('')), []);
});
