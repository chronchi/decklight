import java.io.File
import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("rust")
}

val tauriProperties = Properties().apply {
    val propFile = file("tauri.properties")
    if (propFile.exists()) {
        propFile.inputStream().use { load(it) }
    }
}

// Release signing (T7): the keystore is the user's, outside the repo (plan §6.3.3). The file is
// gen/android/keystore.properties (gitignored, `gen/android/.gitignore:17`), so `../keystore.properties` from this
// module. Debug builds never read it; a release build without it fails loud below instead of emitting -unsigned.
val keystorePropsFile = file("../keystore.properties")
val hasReleaseKeystore = keystorePropsFile.isFile
val keystoreProps = Properties().apply {
    if (hasReleaseKeystore) {
        keystorePropsFile.inputStream().use { load(it) }
    }
}
fun keystoreValue(key: String): String =
    keystoreProps.getProperty(key)?.takeIf { it.isNotBlank() }
        ?: throw GradleException("ALERT: $keystorePropsFile has no $key (storeFile/storePassword/keyAlias/keyPassword)")

android {
    compileSdk = 36
    namespace = "com.decklight.app"
    defaultConfig {
        manifestPlaceholders["usesCleartextTraffic"] = "false"
        applicationId = "com.decklight.app"
        minSdk = 30
        targetSdk = 36
        versionCode = tauriProperties.getProperty("tauri.android.versionCode", "1").toInt()
        versionName = tauriProperties.getProperty("tauri.android.versionName", "1.0")
    }
    // The release certificate: one keystore, absolute storeFile (the keystore lives outside the module and the repo).
    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                val store = File(keystoreValue("storeFile"))
                if (!store.isAbsolute) {
                    throw GradleException("ALERT: storeFile in $keystorePropsFile must be an absolute path, got \"${store.path}\"")
                }
                if (!store.isFile) {
                    throw GradleException("ALERT: the release keystore ${store.path} does not exist")
                }
                storeFile = store
                storePassword = keystoreValue("storePassword")
                keyAlias = keystoreValue("keyAlias")
                keyPassword = keystoreValue("keyPassword")
            }
        }
    }
    // decklight: native libs extracted to disk, so ort can dlopen libonnxruntime.so by path (rust/app lib.rs).
    packaging {
        jniLibs.useLegacyPackaging = true
    }
    buildTypes {
        getByName("debug") {
            applicationIdSuffix = ".debug"
            manifestPlaceholders["usesCleartextTraffic"] = "false"
            isDebuggable = true
            isJniDebuggable = true
            isMinifyEnabled = false
            packaging {
                jniLibs.keepDebugSymbols.add("*/arm64-v8a/*.so")
                jniLibs.keepDebugSymbols.add("*/armeabi-v7a/*.so")
                jniLibs.keepDebugSymbols.add("*/x86/*.so")
                jniLibs.keepDebugSymbols.add("*/x86_64/*.so")
            }
        }
        getByName("release") {
            optimization {
               enable = true
            }
            if (hasReleaseKeystore) {
                signingConfig = signingConfigs.getByName("release")
            }
            proguardFiles(
                *fileTree(".") {
                  include("**/*.pro")
                  exclude("build/**")
                }.files.toTypedArray()
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    buildFeatures {
        buildConfig = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_1_8
    }
}

rust {
    rootDirRel = "../../../"
}

// A release build without the keystore must fail with this message, not emit an -unsigned APK (T7). Runs when the
// task graph is ready, so debug builds and IDE sync are unaffected.
gradle.taskGraph.whenReady {
    if (!hasReleaseKeystore && allTasks.any { it.name.contains("Release") }) {
        throw GradleException(
            "ALERT: this release build needs $keystorePropsFile with storeFile (absolute path), storePassword, " +
            "keyAlias and keyPassword. The release APK must be signed; create the keystore outside the repo " +
            "(plan §6.3.3). Debug builds do not need it."
        )
    }
}

dependencies {
    implementation("androidx.webkit:webkit:1.14.0")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-process:2.10.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.4")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.0")
}

apply(from = file("tauri.build.gradle.kts"))
