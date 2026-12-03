# Parlay Guard: always-on Windows laptop hosting

This configuration is **private and paper-only**. The spare Windows laptop runs
the server and live scanners; Tailscale provides remote access without opening
router ports. The laptop must stay powered, online and awake.

## 1. Setup in the repository

Use a local folder outside OneDrive when possible:

    git clone https://github.com/winston-lin-code/parlay_guard.git C:\ParlayGuard\parlay_guard
    cd C:\ParlayGuard\parlay_guard

Or, if you have already cloned Parlay Guard, use your existing project folder
and run git pull there. Install 64-bit Python 3.12 first.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\setup_server.ps1

This installs requirements into .venv_server and creates an encrypted token
under data\paper_trades\paper_ev_token.dpapi. Encryption uses Windows DPAPI;
the token can only be decrypted by the *same Windows user on this laptop*.
Both the token and paper ledger are Git-ignored.

## 2. Test it before scheduling

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\run_server.ps1

Open http://127.0.0.1:8000/paper-ev on the laptop. Do not run run_dev.ps1
simultaneously. The watchdog runs a single Uvicorn worker on localhost without
auto-reload, restarts after unexpected exits, and captures logs. It explicitly
disables the direct Polymarket US order feature and older auto-paper intents.

To view the encrypted paper token on the laptop for entering in the dashboard:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\show_paper_token.ps1

Do not share the token in chat. Press Ctrl+C to end the test instance before
starting the scheduled instance.

## 3. Start it at every Windows boot, even before sign-in

Open **PowerShell as Administrator**, signed in as the same user who ran setup.
From the repository directory:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\register_autostart.ps1

Windows will prompt locally for the actual Windows account **password**
(not a Windows Hello PIN). The script registers the ParlayGuard24x7 task
at system startup, lets it run whether logged on or not, disables the usual
three-day execution time limit, avoids duplicate instances, and starts it
immediately. The Windows password is passed only to Task Scheduler, not saved
in project files. If Windows can't register password-backed startup tasks for
your account, configure the equivalent settings in Task Scheduler GUI.
An At-logon alternative needs an initial login after reboot.

Check status:

    Get-ScheduledTask -TaskName ParlayGuard24x7 | Select-Object TaskName, State
    Get-Content .\data\server_logs\watchdog.log -Tail 20
    Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/paper-ev

To stop/remove:

    Stop-ScheduledTask -TaskName ParlayGuard24x7
    Unregister-ScheduledTask -TaskName ParlayGuard24x7 -Confirm:$false

## 4. Secure remote access with Tailscale

Install the Tailscale client on both the Windows laptop and your phone, and
sign both into the same tailnet. On Windows, right-click the Tailscale tray
icon > Preferences > **Run unattended**.

In an elevated Windows PowerShell terminal:

    tailscale serve --bg 8000
    tailscale serve status

The status command displays your own private HTTPS address. Open that address
with /paper-ev appended from your phone or the cafe, while connected to
Tailscale. Tailscale Serve forwards HTTPS to localhost:8000 and resumes after
reboot when started with --bg.

Never use Tailscale Funnel, router port forwarding, or a 0.0.0.0 Uvicorn
binding for this personal deployment. Protect your Tailscale account with MFA.
For long-running trusted devices, Tailscale supports disabling node key
expiration in the admin console; do so only if you understand the trade-off.

## 5. Laptop sleep and cooling

In Windows Settings > System > Power & battery, set sleep while plugged in to
**Never**. Screen-off is fine.

To leave it running with the lid closed, Control Panel > Power Options >
Choose what closing the lid does > Plugged in > Do nothing.

Alternatively, from an elevated terminal:

    powercfg /change standby-timeout-ac 0

Keep the laptop on AC power with a hard, ventilated surface and unobstructed
fans. Expect occasional downtime during internet/power outages and Windows
restarts; the boot task brings the program back after the OS restarts.

## 6. Persistence, capacity and limitations

Persistent paper database:
    data\paper_trades\all_sports_ev.sqlite3

Encrypted paper access token:
    data\paper_trades\paper_ev_token.dpapi

Server logs:
    data\server_logs\watchdog.log
    data\server_logs\server-*-out.log
    data\server_logs\server-*-err.log

The default PG_MAX_GAMES setting is 6 and Uvicorn runs with one worker to
reduce pressure on an 8 GB laptop. The GPU is not required. The application
still starts its scanner background threads; monitor CPU, RAM and heat.

Back up the SQLite file while the service is stopped or by using SQLite
online backup. Do not delete the data/paper_trades folder when updating Git.
The Windows-encrypted token cannot be decrypted if moved to another machine.

**The new auto-paper strategy lab does automatically record eligible
simulated entries**, when the Windows run_server.ps1 launcher enables
PG_AUTO_PAPER_STRATEGIES=1. The Original manual tab still requires clicking
Paper wager. Both manual and automatic portfolios require manually confirmed
settlement for now. See docs/AUTO_PAPER_STRATEGIES.md. The older WCBB Anytime
has a separate ledger.

For a server that is not reachable, check newest error log and port 8000.
For phone errors, check localhost first, then Tailscale Serve and unattended
mode. For missing paper ROI, check the persistent SQLite path.

Official docs:
- https://tailscale.com/docs/reference/tailscale-cli/serve
- https://tailscale.com/docs/how-to/run-unattended
- https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/register-scheduledtask
