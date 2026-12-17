# Windows upgrades in 3.0.1

## Recovering an older installation

If the old Update button does nothing, download the Windows x64 setup executable from [GitHub Releases](https://github.com/AliSharjeell/SilentWhisper/releases). Check that the release is at least 3.0.1 to get the new updater. Quit Silent Whisper from the tray first. Closing the window normally leaves it running.

Run setup using the existing install location. Leave any option to remove application data unchecked. Start Silent Whisper from the Start menu and check the version in Settings. The first start may need internet access to sync Python dependencies. Models and settings stay in the existing application data directories.

If a shortcut opens an older version, check its target against the registered install location. A source checkout, a manually copied executable and a registered Windows installation can coexist. The installer updates the registered copy only. Avoid deleting app data or other project directories to fix a shortcut.

For a crash report, include the old and new version, the step that failed and the error shown. If the decoder stopped, review the last error in `%LOCALAPPDATA%\com.alisharjeell.webcamtotext\.local\engine.log`. Remove private paths and dictated text before sharing an excerpt.

## Release checklist

- Use a stable GitHub release with a newer version and an asset ending in `_x64-setup.exe`. Verify the release API reports a nonzero size and a SHA-256 digest.
- Keep the Tauri identifier, publisher, product name and registry scope stable. Setup restores the per-user install directory. The app passes `/P /UPDATE /R` for passive in-place replacement and a success-only restart.
- Run `cargo test --locked --manifest-path src-tauri/Cargo.toml -j 1`, `npm run build` and the NSIS bundle build. Run `scripts/test-upgrade.ps1 -App <built-exe>` with the versioned app executable, not the installer. The fixture exercises the production hooks without writing registration keys or launching the app.
- Before general rollout, test the signed or final distributed installer on a disposable Windows account. Upgrade a stock 3.0.0 installation and an older installation in a custom directory. Check the tray, version, Start menu target, uninstall entry, model selection, saved shortcut, first launch and second launch. Repeat with network access disabled after setup.
- Test a subsequent upgrade from 3.0.1 using a controlled release feed. Older clients still use their original download and restart code until they have installed the fix. Confirm interrupted or altered downloads never launch, dictation blocks replacement, and a failed install offers recovery.
