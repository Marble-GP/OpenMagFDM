// Page "Files".
import { loadLibraries } from '../core/libraries.js';
import {
    backupSelectAll, backupSelectAllExceptResults, backupToggleCategory, backupToggleFolder, backupToggleItem,
    closeBackupModal, downloadBackup, importUserData, openBackupModal,
} from '../files/backup.js';
import {
    closeFileEditor, deleteSelectedUserFiles, fileEditorChanged, fileManagerDelete, fileManagerDownload,
    fileManagerEdit, fileManagerOpen, initializeFileManager, keepFileEditorChanges, refreshUserFiles,
    renderUserFiles, restoreFileOperations, saveFileEditor, toggleAllUserFiles, uploadModelFile,
    userFileSelectionChanged,
} from '../files/file-manager.js';

export const handlers = {
    backupSelectAll, backupSelectAllExceptResults, backupToggleCategory, backupToggleFolder, backupToggleItem,
    closeBackupModal, closeFileEditor, deleteSelectedUserFiles, downloadBackup, fileEditorChanged, fileManagerDelete, fileManagerDownload, fileManagerEdit,
    fileManagerOpen, importUserData, keepFileEditorChanges, openBackupModal, refreshUserFiles,
    renderUserFiles, saveFileEditor, toggleAllUserFiles, uploadModelFile, userFileSelectionChanged,
};

export async function init() {
    await loadLibraries('workspaceCore');
    // A deletion that was running when the page was closed is followed to its end.
    void restoreFileOperations();
}

export function enter() {
    initializeFileManager();
}
