plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.jetbrains.kotlin.android)
}

val androidPreview = providers.gradleProperty("flagtuneAndroidPreview").map { it == "true" }.orElse(false)

android {
    namespace = "com.example.llama"
    compileSdk = 36
    ndkVersion = "29.0.13113456"

    defaultConfig {
        applicationId = "io.flagtune.mobile.prototype"
        manifestPlaceholders["flagtuneLabel"] = "Flagtune"

        minSdk = 33
        targetSdk = 36
        ndk { abiFilters += "arm64-v8a" }

        versionCode = 4
        versionName = "0.5.0-android-preview.2"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {
            useSupportLibrary = true
        }
    }

    packaging { jniLibs.useLegacyPackaging = true }

    buildTypes {
        debug {
            applicationIdSuffix = ".preview"
            manifestPlaceholders["flagtuneLabel"] = "Flagtune Preview"
            isMinifyEnabled = false
            isShrinkResources = false
            proguardFiles(
                getDefaultProguardFile("proguard-android.txt"),
                "proguard-rules.pro"
            )
        }
        release {
            if (androidPreview.get()) {
                applicationIdSuffix = ".workpreview"
                manifestPlaceholders["flagtuneLabel"] = "Flagtune Work Preview"
            }
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(libs.bundles.androidx)
    implementation(libs.material)

    implementation(project(":lib"))

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}
