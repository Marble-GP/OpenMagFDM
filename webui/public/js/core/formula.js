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
    if (!known) return null;
    try {
        const result = calculated(numbers);
        return Number.isFinite(result) ? result : null;
    } catch { return null; } // brackets without end
}

// In the order of the solver (tinyexpr): powers from left to right and after the sign, so 2^3^2 is 64 and -2^2 is 4.
// NaN: something else than numbers, + - * / ^ (or **) and brackets.
function calculated(text) {
    const parts = text.match(/(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|\*\*|\S/g) ?? [];
    let at = 0;
    const next = signs => signs.includes(parts[at]) ? parts[at++] : null;
    const value = () => {
        if (!next('(')) return Number(parts[at++]);
        const inner = sum();
        return next(')') ? inner : NaN;
    };
    const signed = () => { let sign = 1; for (let found; (found = next('+-'));) if (found === '-') sign = -sign; return sign * value(); };
    const power = () => { let left = signed(); while (next(['^', '**'])) left **= signed(); return left; };
    const product = () => { let left = power(); for (let found; (found = next('*/'));) left = found === '*' ? left * power() : left / power(); return left; };
    const sum = () => { let left = product(); for (let found; (found = next('+-'));) left = found === '+' ? left + product() : left - product(); return left; };
    const result = sum();
    return at === parts.length ? result : NaN;
}
