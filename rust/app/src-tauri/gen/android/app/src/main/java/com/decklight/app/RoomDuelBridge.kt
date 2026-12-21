package com.decklight.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.view.WindowManager
import android.webkit.JavascriptInterface

/**
 * The page's handle on [RoomDuelService] (plan docs/plans/2026-12-11-online-rooms.md §6.9). JS contract, available
 * as `window.DecklightRoomDuel` in the WebView (Android only; the desktop has no bridge):
 *
 * - `start() -> string`
 *   Starts the foreground service that keeps a room duel alive with the screen off (returns "" or the platform's
 *   error). Called once when the room session becomes live (web/app.js `syncRoomDuel`); the app is on screen at that
 *   moment, which is what Android's background-start rule requires. Asks for POST_NOTIFICATIONS the first time, the
 *   same way the download job does; a refused permission hides the notification but does not stop the duel.
 *
 * - `stop()`
 *   Stops it on match end, a closed/refused room or explicit Leave. Safe to call when it is not running.
 *
 * The bridge never surrenders, answers or changes the game: a duel ends only on a socket error, the process dying
 * or the user leaving (B2-1, B2-9).
 */
class RoomDuelBridge(private val activity: MainActivity) {
  @JavascriptInterface
  fun start(): String {
    if (Build.VERSION.SDK_INT >= 33 &&
      activity.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
    ) {
      activity.runOnUiThread {
        activity.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), NOTIFICATIONS_REQUEST)
      }
    }
    // The visible screen stays on while the duel is on screen; the service's wake lock covers screen-off
    // (plan §6.9). Turning the screen off by hand still works and keeps the duel running.
    activity.runOnUiThread {
      activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }
    return RoomDuelService.start(activity)
  }

  @JavascriptInterface
  fun stop() {
    activity.runOnUiThread {
      activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }
    RoomDuelService.stop(activity)
  }

  companion object {
    private const val NOTIFICATIONS_REQUEST = 7110
  }
}
