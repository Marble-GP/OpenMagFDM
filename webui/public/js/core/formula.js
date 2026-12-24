// Numbers of a configuration: a plain one, or a formula of numbers, pi, + - * / ^ ( ) and the $variables
// of the file. Functions, $H, $step and the like are evaluated by the solver only.

/**
 * @param {*} value - Value of a YAML key
 * @param {object} variables - The variables block of the file
 * @returns {number|null} - null: not a number that is known before the run
 */
export function formulaValue(value, variables = {}, depth = 0) {
    if (typeof value === 'number') return Number.isFinite(value) ? value : null;
    if (typeof value !== 'string' || depth > 8) return null;
    let known = true;
    const numbers = value.replace(/\$\{?([A-Za-z_]\w*)\}?/g, (_, name) => {
        const inner = Object.hasOwn(variables || {}, name) ? formulaValue(variables[name], variables, depth + 1) : null;
        if (inner === null) known = false;
        return `(${inner})`;
    }).replace(/\bpi\b/gi, `(${Math.PI})`);
    if (!known || !/\d/.test(numbers) || !/^(?:[\d.\s+\-*/^()]|(?<=[\d.])[eE](?=[+\-\d]))+$/.test(numbers)) return null;
    try {
        const result = Function(`"use strict"; return (${numbers.replace(/\^/g, '**')});`)();
        return typeof result === 'number' && Number.isFinite(result) ? result : null;
    } catch { return null; }
}
