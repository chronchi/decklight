package com.decklight.app

import android.app.LocaleManager
import android.content.res.Resources
import android.os.Build
import android.util.Log
import android.webkit.JavascriptInterface
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.json.JSONObject

/**
 * The page's view of Android's per-app language (plan docs/plans/i18n.md §4 and Revision 1 "Language transport").
 *
 * JS contract, available as `window.DecklightLocale` in the WebView (Android only; the desktop has no bridge):
 *
 * - `DecklightLocale.get() -> string`
 *   The BCP 47 tag in effect for the app: the per-app language chosen here or in Android Settings › Apps › decklight ›
 *   Language (`AppCompatDelegate.getApplicationLocales()`), or, when that list is empty (follow the system), the top
 *   system locale (`LocaleListCompat.getAdjustedDefault()[0]`). Examples: "pt-BR", "en-US". Never undefined; `""`
 *   only if the platform hands back no locale at all.
 *   The active locale for rendering is the page's decision: `?lang=<tag>` wins, then the stored `ygo-lang`, then this
 *   tag when `ygo-lang` is "system" (web/lib/i18n.js owns that chain; the bridge only reports Android's choice).
 *
 * - `DecklightLocale.system() -> string`
 *   The phone's own top language, ignoring the per-app choice (`LocaleManager.getSystemLocales()` on API 33+, else
 *   `Resources.getSystem()`): what "System default" would give. `get()` cannot tell it once a per-app language is set.
 *
 * - `DecklightLocale.set(tag) -> string`
 *   Sets the app's per-app language through `AppCompatDelegate.setApplicationLocales` and returns the tag now in
 *   effect (same shape as get(); compare with `tag` to confirm). `""` clears the override and follows the system.
 *   Called with a tag from `web/i18n/locales.json`; AppCompat persists it on API < 33 (the manifest's
 *   AppLocalesMetadataHolderService with autoStoreLocales) and the system owns it on API 33+, so this picker and
 *   Android Settings › Apps › Language stay in sync. Runs on the UI thread (AppCompat requires it) and waits up to
 *   3 s; a tag the platform refuses is logged and the previous tag is returned.
 *
 * - event `decklight-locale` on `window`, `detail` = the tag
 *   Dispatched after the user changes the language in Android Settings (onConfigurationChanged; the activity keeps
 *   `configChanges="locale"`) and on every resume (onResume), because the system may apply the per-app language while
 *   the app is in the background. The page listens with
 *   `window.addEventListener('decklight-locale', e => applyLocale(e.detail))`; it must keep the user's in-app choice
 *   (`ygo-lang`) in charge and only follow the event while that choice is "system".
 */
class LocaleBridge(private val activity: MainActivity) {
  @JavascriptInterface
  fun get(): String = currentTag()

  @JavascriptInterface
  fun system(): String {
    val locales = if (Build.VERSION.SDK_INT >= 33) {
      activity.getSystemService(LocaleManager::class.java)?.systemLocales
    } else {
      Resources.getSystem().configuration.locales
    }
    val locale: Locale? = if (locales == null || locales.isEmpty) null else locales.get(0)
    return (locale ?: Locale.getDefault()).toLanguageTag()
  }

  @JavascriptInterface
  fun set(tag: String): String {
    var applied = currentTag()
    val done = CountDownLatch(1)
    activity.runOnUiThread {
      try {
        AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(tag.trim()))
      } catch (e: Exception) {
        Log.w(TAG, "per-app language '$tag' was not accepted", e)
      }
      applied = currentTag()
      done.countDown()
    }
    done.await(3, TimeUnit.SECONDS)
    return applied
  }

  companion object {
    private const val TAG = "decklight"

    /** The tag the page should use: per-app locales, else the system default (never a list lookup that can throw). */
    fun currentTag(): String {
      val locales = AppCompatDelegate.getApplicationLocales()
      return tagOf(if (locales.isEmpty()) LocaleListCompat.getAdjustedDefault() else locales)
    }

    /** The JS that tells the page the language changed; the quoting keeps any tag safe as a JS string literal. */
    fun announceScript(tag: String): String =
      "window.dispatchEvent(new CustomEvent('decklight-locale',{detail:${JSONObject.quote(tag)}}))"

    private fun tagOf(locales: LocaleListCompat): String {
      val locale: Locale? = locales.get(0)
      return (locale ?: Locale.getDefault()).toLanguageTag()
    }
  }
}
