'use strict';
// Which graphics processors the helper's models can use on this computer, and what is missing where they cannot. Nothing is
// installed or changed here: the page tells the user what to get from the maker of the device.
const path = require('node:path');
const { execFile } = require('node:child_process');
const { windowsSystemCommand } = require('../automation/access');

const MIB = 1024 ** 2, GIB = 1024 ** 3;
const VENDORS = Object.freeze({
    '10DE': { name: 'NVIDIA', page: 'https://www.nvidia.com/en-us/drivers/' },
    1002: { name: 'AMD', page: 'https://www.amd.com/en/support/download/drivers.html' },
    8086: { name: 'Intel', page: 'https://www.intel.com/content/www/us/en/support/detect.html' }
});
const LIBRARY = 'https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist';
const run = (file, args) => new Promise(resolve => execFile(file, args, { timeout: 30000, windowsHide: true, encoding: 'utf8', maxBuffer: 4 * MIB, cwd: path.dirname(file) },
    (error, stdout = '') => resolve({ status: error ? error.code ?? 'stopped' : 0, stdout })));
const plain = name => name.toLowerCase().replace(/\((r|tm|c)\)|[^a-z0-9]/g, '');

// Where nobody tells the size of a device's own memory: all of NVIDIA's have their own, but for those in small boards.
const ownOf = ({ name, total }) => /nvidia|geforce|quadro|tesla/i.test(name) && !/tegra|orin|xavier/i.test(name) ? total : null;
// "  Vulkan0: AMD Radeon(TM) 890M Graphics (17212 MiB, 16351 MiB free)"
const usable = text => [...text.matchAll(/^\s+\w+\d+: (.+) \((\d+) MiB, (\d+) MiB free\)\s*$/gm)].map(([, name, total, free]) => ({ name, total: total * MIB, free: free * MIB }));
// Windows knows a device by its number even when it has no driver for it. The size of its own memory is only in the registry:
// a processor's graphics have little or none and take the computer's.
const QUERY = `[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ErrorActionPreference='SilentlyContinue'
$own=@{}; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' | ForEach-Object { if($_.DriverDesc){ $own[$_.DriverDesc]=$_.'HardwareInformation.qwMemorySize' } }
ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_VideoController | ForEach-Object { @{ name=$_.Name; place=$_.PNPDeviceID; version=$_.DriverVersion; date=$(if($_.DriverDate){$_.DriverDate.ToString('yyyy-MM-dd')}); code=$_.ConfigManagerErrorCode; own=$(if($_.Name){$own[$_.Name]}) } })`;
// Screens of virtual machines and of remote control are of none of the makers.
const adaptersOf = json => (json.trim() ? JSON.parse(json) : []).flatMap(({ name, place, version, date, code, own }) => {
    const [, vendor, device] = /^PCI\\VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})/i.exec(place ?? '') ?? [], maker = VENDORS[vendor?.toUpperCase()];
    if (!maker) return [];
    // With Windows' own basic driver the name says nothing about the device.
    const basic = !name || /^microsoft basic/i.test(name);
    return [{ maker: maker.name, page: maker.page, name: basic ? `${maker.name} graphics (device ${device.toUpperCase()})` : name, version: basic ? null : version ?? null, date: basic ? null : date ?? null, code: code ?? 0, own: Number.isFinite(own) ? own : null, basic }];
});
// Why a device cannot be used: disabled (in Windows), missing (no driver), faulty (the driver reports an error), unsuitable
// (the driver runs, but without Vulkan, which llama.cpp needs), or null. One beside a usable device may be left out for good
// reasons: there only what Windows itself reports counts.
const faultOf = ({ code, basic }, others) => code === 22 ? 'disabled' : basic || code === 28 ? 'missing' : code ? 'faulty' : others ? null : 'unsuitable';

// state: usable; attention (there is a device, but it cannot be used); none (the processor does the work); failed (llama.cpp
// itself does not start; library: where to get the part of Windows that is missing).
async function diagnose(executable, { platform = process.platform, execute = run } = {}) {
    const known = async () => {
        if (platform !== 'win32') return [];
        // Without this answer the other one still tells what can be used.
        try { return adaptersOf((await execute(windowsSystemCommand('WindowsPowerShell\\v1.0\\powershell.exe'), ['-NoProfile', '-NonInteractive', '-Command', QUERY])).stdout); } catch { return []; }
    };
    const [listed, adapters] = await Promise.all([execute(executable, ['--list-devices']), known()]);
    // Without the Visual C++ runtime Windows ends the program before it begins: 0xC0000135, or 0xC0000139 with an old one.
    if (listed.status !== 0) return { state: 'failed', library: [0xC0000135, 0xC0000139].includes(listed.status >>> 0) ? LIBRARY : null, devices: [], problems: [] };
    const devices = usable(listed.stdout).map(device => ({ ...device, own: adapters.find(({ name }) => plain(name) === plain(device.name))?.own ?? ownOf(device) }));
    const problems = adapters.filter(({ name }) => !devices.some(device => plain(device.name) === plain(name))).flatMap(({ basic, own, ...adapter }) => {
        const fault = faultOf({ ...adapter, basic }, devices.length > 0);
        return fault ? [{ ...adapter, fault }] : [];
    });
    return { state: devices.length ? 'usable' : problems.length ? 'attention' : 'none', library: null, devices, problems };
}
// How much of a model of this size goes to the memory of a graphics card. Less than 4 GiB is the share that a processor's own
// graphics have reserved: there the model takes the computer's memory.
const onCard = ({ devices }, size) => Math.min(size, Math.max(0, ...devices.map(({ own, free }) => own >= 4 * GIB ? Math.min(own, free) : 0)));
// How a model runs here: graphics (all of it), partly (the rest on the processor), processor, or none: it needs more memory
// than there is. needed: with its working memory; 2 GiB remain for the system.
function fitOf({ devices }, { size, needed }, memory) {
    const own = Math.max(0, ...devices.map(device => device.own ?? 0)), place = Math.max(0, ...devices.map(({ total }) => total));
    if (own >= size + GIB) return 'graphics';
    // A device that may have memory of its own gets the benefit of the doubt.
    if (memory + Math.max(0, ...devices.map(device => device.own ?? device.total)) < needed + 2 * GIB) return 'none';
    return place >= size + GIB ? 'graphics' : devices.length ? 'partly' : 'processor';
}
module.exports = { diagnose, fitOf, onCard };
