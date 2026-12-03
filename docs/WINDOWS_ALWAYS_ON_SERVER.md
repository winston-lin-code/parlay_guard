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

This installs requirements into .venv_server and prepares the ignored paper
database directory. No paper trading key or Windows account password is
needed. The Windows launcher explicitly enables password-free access only
for the private localhost/Tailscale Serve interface.

## 2. Test it before scheduling

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\run_server.ps1

Open http://127.0.0.1:8000/paper-ev on the laptop. Do not run run_dev.ps1
simultaneously. The watchdog runs a single Uvicorn worker on localhost without
auto-reload, restarts after unexpected exits, and captures logs. It explicitly
disables the direct Polymarket US order feature and older auto-paper intents.

The dashboard requires no paper access key on this private laptop setup.
Press Ctrl+C to end the test instance before starting the scheduled instance.

## 3. Start automatically at Windows sign-in (no account password)

Open PowerShell **as the same signed-in Windows user** who will run the server.
An administrator shell may be required only to replace a previous task owned
by a different account.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\register_autostart.ps1

The script registers the ParlayGuard24x7 task with the *Interactive* logon
mode and an **At logon** trigger. It does not ask for a Windows account
password or store account credentials. The server starts automatically after
you sign in and keeps running while the laptop is locked. **After a reboot,
you must sign into Windows once** before the server can start. The script
replaces the old task definition but does not delete your paper database.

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
reboot when started with --bg. Anyone permitted to reach this service in
your tailnet can view and change paper trades without a separate paper key,
so restrict tailnet membership and maintain Tailscale security. Never use Funnel.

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
restarts; the sign-in task brings the program back after you log in again.

## 6. Persistence, capacity and limitations

Persistent paper database:
    data\paper_trades\all_sports_ev.sqlite3

Server logs:
    data\server_logs\watchdog.log
    data\server_logs\server-*-out.log
    data\server_logs\server-*-err.log

The default PG_MAX_GAMES setting is 6 and Uvicorn runs with one worker to
reduce pressure on an 8 GB laptop. The GPU is not required. The application
still starts its scanner background threads; monitor CPU, RAM and heat.

Back up the SQLite file while the service is stopped or by using SQLite
online backup. Do not delete the data/paper_trades folder when updating Git.
An old DPAPI token file may remain from an earlier setup; it is not used
by the password-free server. Do not delete the SQLite paper database.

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
