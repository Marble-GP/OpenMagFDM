// List of the uploaded images.
import { AppState } from '../core/state.js';

export async function refreshImageList() {
    try {
        const response = await fetch(`/api/images?userId=${AppState.userId}`);
        if (!response.ok) throw new Error('Failed to load images');

        const result = await response.json();
        const select = document.getElementById('imageSelect');
        const currentValue = select.value;

        select.innerHTML = '<option value="">Select uploaded image...</option>';
        result.images.forEach(img => {
            const option = document.createElement('option');
            option.value = img;
            option.textContent = img;
            select.appendChild(option);
        });

        if (result.images.includes(currentValue)) {
            select.value = currentValue;
        }
    } catch (error) {
        console.error('Error loading image list:', error);
    }
}
