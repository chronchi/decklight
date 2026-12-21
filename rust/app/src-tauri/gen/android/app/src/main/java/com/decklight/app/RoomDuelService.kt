package com.decklight.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log

/**
 * Keeps a room duel running while the screen is off or the activity is paused (plan
 * docs/plans/2026-12-11-online-rooms.md §6.9; findings B2-1, B2-9).
 *
 * A duel is a WebSocket session inside the app's Rust server, so Android cutting the backgrounded app's network
 * would end it for the opponent too. The service is a `specialUse` foreground service holding a partial wake lock:
 * the app's room command starts it on join ([RoomDuelBridge.start]) and stops it on match end or explicit Leave
 * ([RoomDuelBridge.stop]). Screen-off and an activity pause are not triggers; only a socket error, the process
 * dying or the user leaving ends the duel. Nothing here surrenders or answers for the player.
 *
 * The notification says only that a duel is in progress: it never names the opponent or the room.
 */
class RoomDuelService : Service() {
  private var wake: PowerManager.WakeLock? = null

  override fun onCreate() {
    super.onCreate()
    channel(this)
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      // stopForeground/stopSelf: the duel ended or the user left, so the service must not linger.
      stopSelf()
      return START_NOT_STICKY
    }
    val n = notification(this)
    if (Build.VERSION.SDK_INT >= 34) {
      startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
    } else {
      startForeground(NOTIFICATION_ID, n)
    }
    if (wake == null) {
      val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
      wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_TAG).apply {
        setReferenceCounted(false)
        acquire()
      }
    }
    // A process death ends the duel (there is no reconnect in v0.4.0): never restart this service without one.
    return START_NOT_STICKY
  }

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onDestroy() {
    wake?.let { if (it.isHeld) it.release() }
    wake = null
    super.onDestroy()
  }

  companion object {
    const val ACTION_START = "com.decklight.app.action.ROOM_DUEL_START"
    const val ACTION_STOP = "com.decklight.app.action.ROOM_DUEL_STOP"
    private const val NOTIFICATION_ID = 7110
    private const val CHANNEL = "room_duel"
    private const val WAKE_TAG = "decklight:room-duel"

    // Strings, not literals: the channel keeps the name it was created with for this install, so the locale in
    // effect at the first duel after an update is the one the user sees (Android never renames a channel).
    private fun channel(c: Context) {
      val nm = c.getSystemService(NOTIFICATION_SERVICE) as NotificationManager
      nm.createNotificationChannel(
        NotificationChannel(
          CHANNEL, c.getString(R.string.channel_room_duel), NotificationManager.IMPORTANCE_LOW
        ).apply { description = c.getString(R.string.channel_room_duel_desc) }
      )
    }

    private fun notification(c: Context): Notification = Notification.Builder(c, CHANNEL)
      .setSmallIcon(android.R.drawable.ic_media_play)
      .setContentTitle(c.getString(R.string.notif_room_duel))
      .setOngoing(true)
      .setOnlyAlertOnce(true)
      .setContentIntent(
        PendingIntent.getActivity(
          c, 0, Intent(c, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
          PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
      )
      .build()

    /** Starts the service (call from a user's join, while the app is on screen). Returns "" or the error. */
    fun start(c: Context): String = try {
      c.startForegroundService(Intent(c, RoomDuelService::class.java).setAction(ACTION_START))
      ""
    } catch (e: Exception) {
      Log.w("decklight", "cannot start the room duel service", e)
      e.message ?: e.javaClass.simpleName
    }

    fun stop(c: Context) {
      try {
        c.stopService(Intent(c, RoomDuelService::class.java).setAction(ACTION_STOP))
      } catch (e: Exception) {
        Log.w("decklight", "cannot stop the room duel service", e)
      }
    }
  }
}
