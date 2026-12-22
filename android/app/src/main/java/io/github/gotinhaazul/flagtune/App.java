package io.github.gotinhaazul.flagtune;

import android.app.Application;

/** Holds the one engine, which outlives the activity. */
public final class App extends Application {
    Engine engine;

    @Override
    public void onCreate() {
        super.onCreate();
        engine = new Engine(this);
    }
}
