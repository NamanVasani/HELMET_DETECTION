# Helmet on your phone (owner only)

The Helmet dashboard can be installed on your phone like a normal app. It is the same dashboard you use on
the Mac, with its own icon and full screen. Only you can use it, for two reasons:

1. **Login.** Every page of data and every API needs your Helmet username and password.
2. **Tailscale.** A free private network. Only devices signed in to *your* Tailscale account (your phone and
   your Mac) can even reach the app. Nobody else on the internet can see it.

Privacy: the phone app keeps only the empty app "shell" (page layout, styles, icon) for faster opening.
It never stores events, photos, number plates, exports or the live video on the phone.

---

## Part 1 — Set up Tailscale (one time, about 10 minutes, free)

You need: your Mac, your phone, and one account (Google, Microsoft, Apple or GitHub login works).

1. **Make an account.** Open <https://tailscale.com>, click **Get started**, sign in. The Personal plan is free.
2. **Mac.** Download Tailscale for macOS from <https://tailscale.com/download> (or the Mac App Store). Open it,
   click the Tailscale icon in the top menu bar, and **Log in** with the same account.
3. **Phone.** Install **Tailscale** from the Play Store (Android) or App Store (iPhone). Open it, log in with the
   same account, and allow the VPN when it asks.
4. **Check.** On <https://login.tailscale.com/admin/machines> you should see exactly two devices: your Mac and
   your phone. If you see anything else, remove it.
5. **Turn on HTTPS names.** In the admin page open **DNS**, make sure **MagicDNS** is on, then click
   **Enable HTTPS**. Phones need HTTPS to install an app.
6. **Find your Mac's name.** In the admin page, your Mac has a name like `my-mac.tail1234.ts.net`.
   Write it down. The part after the first dot (`tail1234.ts.net`) is your *tailnet name*.

### Share the dashboard inside Tailscale only

Helmet keeps running on the Mac at port 8003 (it is never opened to the internet). Tailscale passes it on, with a
real HTTPS certificate, to your own devices only.

1. Open **Terminal** on the Mac and run:

   ```
   tailscale serve --bg 8003
   ```

   (If `tailscale` is "not found", use `/Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg 8003`.)
   It prints an address like `https://my-mac.tail1234.ts.net`.
   **Never use `tailscale funnel`** — funnel puts the app on the public internet.
2. Tell Helmet to accept that name. **If Helmet runs as the background service, this is automatic:** reinstall
   or update the service once Tailscale is signed in, and it adds your Mac's `*.ts.net` name by itself.
   If you start Helmet by hand instead, add your name like this:

   ```
   HELMET_ALLOWED_HOSTS="mac.tail1234.ts.net" .venv/bin/python dashboard.py
   ```

   Without this Helmet answers "Use this dashboard from its configured address" — that is the safety
   check working.
3. To stop sharing later: `tailscale serve reset`.

---

## Part 2 — Install the app on your phone

Keep Tailscale switched **on** in the phone's Tailscale app.

### Android (Chrome)

1. Open Chrome and go to `https://my-mac.tail1234.ts.net` (your own address).
2. Sign in with your Helmet username and password.
3. Tap the **⋮** menu → **Install app** (or **Add to Home screen** → **Install**).
4. The green helmet icon appears on your home screen. Open it from there.

### iPhone (Safari)

1. Open **Safari** (it must be Safari) and go to your address.
2. Sign in.
3. Tap the **Share** button (square with an arrow) → **Add to Home Screen** → **Add**.
4. Open Helmet from the home screen icon.

---

## Everyday use

- Mac must be on, awake and running Helmet; Tailscale must be on in both devices.
- Works on Wi-Fi or mobile data, at home or away.
- Your login lasts 12 hours, then sign in again.
- Lost phone? In the Tailscale admin page remove the phone, and in Helmet change your password
  (this signs out every other session).

## Problems

| What you see | What to do |
| --- | --- |
| Page does not open | Tailscale is off on the phone or Mac, or the Mac is asleep. |
| "Use this dashboard from its configured address" | Add your `*.tailnet.ts.net` name to `HELMET_ALLOWED_HOSTS` and restart Helmet. |
| No "Install app" option | You opened an `http://` address. Use the `https://…ts.net` address. |
| Old look after an update | Close the app fully and open it again. |
