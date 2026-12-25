'use strict';
// Which operations of the helper wait for the user, and the approvals themselves. What the model writes is never an
// approval, and neither is what the agent framework believes: an operation that needs one runs only when redeem() finds
// the user's decision for exactly this operation, and then once.
const crypto = require('node:crypto');
const error = (code, message) => Object.assign(Error(message), { code });
const LIFETIME = 10 * 60 * 1000, KEPT = 2 * 60 * 60 * 1000; // one that has expired is kept for some time, to say so
// Permissions as in the MCP tools. off: not even offered to the model.
const DEFAULTS = Object.freeze({ read: 'auto', check: 'auto', run: 'ask', edit: 'ask', images: 'ask', cancel: 'ask', replace: 'off', delete: 'off' });

class Policy {
    constructor(settings = {}) {
        for (const [permission, mode] of Object.entries(settings)) {
            if (!Object.hasOwn(DEFAULTS, permission) || !['auto', 'ask', 'off'].includes(mode)) throw error('INVALID_INPUT', `Unknown helper permission ${permission}: ${mode}`);
            // Only what changes nothing may run without being asked for.
            if (mode === 'auto' && !['read', 'check'].includes(permission)) throw error('INVALID_INPUT', `${permission} cannot run without approval`);
        }
        this.modes = { ...DEFAULTS, ...settings };
    }
    mode(permission) { return this.modes[permission] ?? 'off'; }
}
class Approvals {
    constructor({ now = Date.now, lifetime = LIFETIME } = {}) { this.now = now; this.lifetime = lifetime; this.entries = new Map(); }
    // operation: what will run, fixed from here on. The caller shows it to the user.
    request({ conversation, user, call, operation }) {
        for (const [id, { expires }] of this.entries) if (this.now() > expires + KEPT) this.entries.delete(id);
        if ([...this.entries.values()].some(entry => entry.conversation === conversation && entry.call === call)) throw error('HELPER_APPROVAL', 'This call was already presented');
        const entry = { id: crypto.randomUUID(), conversation, user, call, operation: JSON.stringify(operation), expires: this.now() + this.lifetime, state: 'waiting' };
        this.entries.set(entry.id, entry);
        return { id: entry.id, expires: entry.expires };
    }
    decide(id, { conversation, user, approved }) {
        const entry = this.entries.get(id);
        if (!entry || entry.conversation !== conversation || entry.user !== user) throw error('HELPER_APPROVAL', 'There is no such request');
        if (entry.state !== 'waiting') throw error('HELPER_APPROVAL', 'This request was already answered');
        if (this.now() > entry.expires) { entry.state = 'expired'; throw error('HELPER_APPROVAL_EXPIRED', 'The request has expired; ask for the operation again'); }
        entry.state = approved === true ? 'approved' : 'denied';
        return entry.state;
    }
    // The approved operation, once.
    redeem({ conversation, user, call }) {
        const entry = [...this.entries.values()].find(e => e.conversation === conversation && e.user === user && e.call === call);
        if (entry?.state !== 'approved') throw error('HELPER_APPROVAL', 'The user has not approved this operation, or it was already carried out');
        if (this.now() > entry.expires) { entry.state = 'expired'; throw error('HELPER_APPROVAL_EXPIRED', 'The approval has expired'); }
        entry.state = 'used';
        return JSON.parse(entry.operation);
    }
    waiting(conversation) { return [...this.entries.values()].filter(entry => entry.conversation === conversation && entry.state === 'waiting'); }
    forget(conversation) { for (const [id, entry] of this.entries) if (entry.conversation === conversation) this.entries.delete(id); }
}
module.exports = { Policy, Approvals, DEFAULTS };
