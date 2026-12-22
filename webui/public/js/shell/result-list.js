// List of the saved results and its picker.
import { AppState } from '../core/state.js';
import { ResultsWorkspace } from './results-workspace.js';

let resultListGeneration = 0;

export async function refreshResultsList({throwOnError=false}={}) {
    const generation = ++resultListGeneration;
    ResultsWorkspace.listLoading();
    try {
        const response = await fetch(`/api/results?userId=${AppState.userId}`,{signal:AbortSignal.timeout(30000)});
        if (!response.ok) throw new Error('Failed to load results');

        const result = await response.json();
        if (!Array.isArray(result.results)) throw new Error('Invalid result list');

        // Fetch descriptions for all results in parallel
        const resultsWithDescriptions = await Promise.all(
            result.results.map(async (res) => {
                try {
                    const folderName = res.path.split('/').pop();
                    const descResponse = await fetch(`/api/user-outputs/${encodeURIComponent(folderName)}/description?userId=${AppState.userId}`,{signal:AbortSignal.timeout(30000)});
                    const descData = await descResponse.json();
                    return {
                        ...res,
                        description: descData.description || ''
                    };
                } catch (error) {
                    console.error(`Failed to fetch description for ${res.name}:`, error);
                    return {
                        ...res,
                        description: ''
                    };
                }
            })
        );

        // A late refresh must neither overwrite a newer list nor undo a choice
        // made while descriptions were loading. Keep the old list on failure.
        if (generation !== resultListGeneration) return result.results;
        const select = document.getElementById('resultSelect');
        const customOptions = document.getElementById('resultSelectOptions');
        const currentValue = select.value;
        select.innerHTML = '<option value="">Select result...</option>';
        customOptions.innerHTML = '';
        const defaultOption = document.createElement('div');
        defaultOption.className = 'custom-select-option';
        defaultOption.setAttribute('data-value', '');
        defaultOption.setAttribute('role', 'option');
        defaultOption.tabIndex = -1;
        defaultOption.innerHTML = '<div class="custom-select-option-main">Select result...</div>';
        customOptions.appendChild(defaultOption);

        resultsWithDescriptions.forEach(res => {
            // Add to native select (for compatibility)
            const option = document.createElement('option');
            option.value = res.path;
            option.textContent = `${res.name} (${res.steps} steps)`;
            select.appendChild(option);

            // Add to custom select with styled description
            const customOption = document.createElement('div');
            customOption.className = 'custom-select-option';
            customOption.setAttribute('data-value', res.path);
            customOption.setAttribute('role', 'option');
            customOption.tabIndex = -1;

            const mainText = document.createElement('div');
            mainText.className = 'custom-select-option-main';
            mainText.textContent = `${res.name} (${res.steps} steps)`;
            mainText.title = mainText.textContent;

            customOption.appendChild(mainText);

            // Add description if available
            if (res.description && res.description.trim()) {
                const descText = document.createElement('div');
                descText.className = 'custom-select-option-description';

                // Truncate description if too long (max 60 characters)
                let description = res.description.trim();
                if (description.length > 60) {
                    description = description.substring(0, 57) + '...';
                }
                descText.textContent = description;

                // Add full description as title (shows on hover)
                customOption.title = res.description;

                customOption.appendChild(descText);
            }

            customOptions.appendChild(customOption);
        });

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
        return [];
    }
}

// Update custom select display to match selected value
export function updateCustomSelectDisplay(value) {
    const display = document.getElementById('resultSelectDisplay');
    const options = document.querySelectorAll('#resultSelectOptions .custom-select-option');

    // Remove 'selected' class from all options
    options.forEach(opt => {
        opt.classList.remove('selected');
        opt.setAttribute('aria-selected', String(opt.getAttribute('data-value') === value));
    });
    display.textContent = value ? value.split(/[\\/]/).pop() : 'Select result...';

    if (!value) {
        display.textContent = 'Select result...';
        display.title = display.textContent;
        ResultsWorkspace.refresh();
        return;
    }

    // Find and mark the selected option
    const selectedOption = Array.from(options).find(opt => opt.getAttribute('data-value') === value);
    if (selectedOption) {
        selectedOption.classList.add('selected');
        // Get the main text (without description)
        const mainText = selectedOption.querySelector('.custom-select-option-main');
        display.textContent = mainText ? mainText.textContent : 'Select result...';
    }
    display.title = display.textContent;
    ResultsWorkspace.refresh();
}
