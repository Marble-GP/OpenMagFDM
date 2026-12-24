// List of the saved results and its picker.
import { resultLabel, resultName } from '../core/names.js';
import { AppState } from '../core/state.js';
import { ResultsWorkspace } from './results-workspace.js';

let resultListGeneration = 0, first = null, newest = null;
/** The first reading of the list, for the pages that wait for it. */
export const resultsListed = () => first ??= refreshResultsList();

function pickerOption(value, text, { note = '', title = '' } = {}) {
    const option = document.createElement('div');
    option.className = 'custom-select-option';
    option.setAttribute('data-value', value);
    option.setAttribute('role', 'option');
    option.tabIndex = -1;
    option.title = title;
    const main = document.createElement('div');
    main.className = 'custom-select-option-main';
    main.textContent = text;
    option.appendChild(main);
    if (note) {
        const description = document.createElement('div');
        description.className = 'custom-select-option-description';
        description.textContent = note;
        option.appendChild(description);
    }
    return option;
}

// A reading that is overtaken by a newer one ends with it: only then the list is there.
export const refreshResultsList = options => newest = readResultsList(options);
async function readResultsList({throwOnError=false}={}) {
    const generation = ++resultListGeneration;
    ResultsWorkspace.listLoading();
    try {
        const response = await fetch(`/api/results?userId=${AppState.userId}`,{signal:AbortSignal.timeout(30000)});
        if (!response.ok) throw new Error('Failed to load results');

        const result = await response.json();
        if (!Array.isArray(result.results)) throw new Error('Invalid result list');

        // A late refresh must neither overwrite a newer list nor undo a choice
        // made meanwhile. Keep the old list on failure.
        if (generation !== resultListGeneration) return newest;
        AppState.results = result.results;
        const select = document.getElementById('resultSelect');
        const customOptions = document.getElementById('resultSelectOptions');
        const currentValue = select.value;
        select.innerHTML = '<option value="">Select result...</option>';
        customOptions.innerHTML = '';
        for (const entry of result.results) {
            const option = document.createElement('option');
            option.value = entry.path;
            option.textContent = resultName(entry);
            select.appendChild(option);
            customOptions.appendChild(pickerOption(entry.path, option.textContent,
                { note: entry.description, title: [entry.name, entry.description].filter(Boolean).join('\n') }));
        }
        if (!result.results.length) customOptions.appendChild(pickerOption('', 'No results yet'));

        // Restore selection if it still exists
        if (result.results.map(r => r.path).includes(currentValue)) {
            select.value = currentValue;
        }
        updateCustomSelectDisplay(select.value);
        ResultsWorkspace.listReady(result.results.length);

        // Return the results for use in loadResults()
        return result.results;
    } catch (error) {
        console.error('Error loading results list:', error);
        if (generation === resultListGeneration) ResultsWorkspace.listFailed(error);
        if(throwOnError)throw error;
        return generation === resultListGeneration ? [] : newest;
    }
}

// Show the value of the picker and mark its entry
export function updateCustomSelectDisplay(value) {
    const display = document.getElementById('resultSelectDisplay');
    for (const option of document.querySelectorAll('#resultSelectOptions .custom-select-option')) {
        const selected = option.getAttribute('data-value') === value;
        option.classList.toggle('selected', selected);
        option.setAttribute('aria-selected', String(selected));
    }
    display.textContent = value ? resultLabel(value) : 'Choose a result';
    display.title = value ? `${display.textContent}\n${value.split(/[\\/]/).pop()}` : '';
    ResultsWorkspace.refresh();
}
