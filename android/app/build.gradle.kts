plugins {
    id("com.chaquo.python") version "17.0.0"
    id("com.android.application") version "8.13.0"
    id("org.jetbrains.kotlin.android") version "2.2.10"
    id("org.jetbrains.kotlin.kapt") version "2.2.10"
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.10"
}
android {
    namespace = "org.fallalert.demo"
    compileSdk = 36
    defaultConfig {
        applicationId = "org.fallalert.demo"
        minSdk = 24
        targetSdk = 34
        versionCode = 10
        versionName = "0.10"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    buildFeatures { compose = true }
    sourceSets["main"].assets.srcDir("../../C/deploy")
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
chaquopy {
    defaultConfig {
        version = "3.10"
        pip {
            install("numpy==1.23.3")
            install("scipy==1.8.1")
        }
    }
    sourceSets.getByName("main") {
        srcDir("../../C/scripts")
        include("mobile_pipeline.py", "bytetrack/**", "skel.py", "judge.py", "window_rule.py")
        exclude("**/__pycache__/**")
    }
}
kotlin {
    compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    implementation("androidx.room:room-runtime:2.7.2")
    kapt("androidx.room:room-compiler:2.7.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
    implementation("androidx.camera:camera-camera2:1.4.2")
    implementation("androidx.camera:camera-lifecycle:1.4.2")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation(platform("androidx.compose:compose-bom:2025.05.01"))
    implementation("androidx.compose.material3:material3")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

