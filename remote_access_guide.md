# Remote & Multi-Device LAN Access Guide

## 1. Overview
`AI_Human_Recognition_System` runs on **Waitress WSGI** bound to `0.0.0.0:5000`, allowing laptops, desktop PCs, Android phones, and tablets on the same Wi-Fi or Ethernet LAN to access the full responsive web console.

---

## 2. Starting the Server in Multi-Device LAN Mode
Run from PowerShell inside `AI_Human_Recognition_System`:
```powershell
cd C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System
.\run_web.ps1
```
*(Optional explicit flags: `.\run_web.ps1 -BindHost 0.0.0.0 -Port 5000 -Threads 8`)*

On startup, `run_web.ps1` prints:
- **Local URL**: `http://127.0.0.1:5000`
- **All Active Network Interfaces** (e.g. `Wi-Fi` and `Ethernet`)
- **Recommended LAN URL** (e.g. `http://192.168.137.198:5000`)

---

## 3. Configuring Windows Firewall (TCP Port 5000)
Windows Firewall blocks inbound LAN connections by default until TCP port `5000` is permitted.

### Automatic Configuration (Run PowerShell as Administrator)
```powershell
cd C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System
.\network_diagnostics.ps1 -FixFirewall
```
Or manually in an **Administrator** PowerShell window:
```powershell
New-NetFirewallRule -DisplayName "AI Human Recognition System (TCP 5000)" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 5000 -Profile Any
```
*(If `run_web.ps1` is launched from an Administrator PowerShell prompt, it creates this rule automatically.)*

---

## 4. Connecting Client Devices (Same Wi-Fi / LAN)

| Device Type | Browser / Steps | URL |
| :--- | :--- | :--- |
| **Host Machine** | Chrome / Edge | `http://127.0.0.1:5000` |
| **Another Windows PC / Mac** | Chrome / Edge / Firefox | `http://<LAN_IP>:5000` |
| **Android Phone** | Chrome Mobile (same Wi-Fi) | `http://<LAN_IP>:5000` |
| **Tablet (Android / iPad)** | Chrome / Safari (same Wi-Fi) | `http://<LAN_IP>:5000` |

### Login Provisioning
- No hardcoded default credentials exist. On first launch, visit `http://127.0.0.1:5000/setup` to create the initial **Administrator** account, or run `python scripts/seed_demo.py` to generate one-time demo accounts with random passwords.

---

## 5. Running Network Diagnostics
```powershell
cd C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System
.\network_diagnostics.ps1
```
This script verifies:
1. Active IPv4 interfaces and primary LAN address
2. Windows Firewall inbound rule status for TCP port `5000`
3. Waitress listener binding (`0.0.0.0:5000`)
4. TCP & HTTP `/health` connectivity on both `127.0.0.1` and the LAN IP

---

## 6. Troubleshooting Remote Connections
- **Phone/PC times out reaching `http://<LAN_IP>:5000`**:
  1. Ensure the client device is on the **same Wi-Fi / subnet** (not mobile cellular data or guest-isolated Wi-Fi).
  2. Run `.\network_diagnostics.ps1 -FixFirewall` in an Administrator PowerShell prompt.
  3. Set the Windows Wi-Fi network profile to **Private** if public-network isolation is enforced by your router or endpoint antivirus.
  4. Check `Get-NetTCPConnection -LocalPort 5000 -State Listen` shows `0.0.0.0` (not `127.0.0.1`).
- **Browser Webcam Button on Remote Devices**:
  - Live `/video_feed` (from the server's webcam) works over HTTP LAN (`http://<LAN_IP>:5000/recognition`).
  - Note that browsers restrict `navigator.mediaDevices.getUserMedia()` ("Browser Cam") on non-localhost HTTP origins unless served over HTTPS.
