package io.github.gotinhaazul.flagtune;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import org.json.JSONObject;

/**
 * Keeps the app alive while it works: a model download, a measurement or an
 * answer goes on with the screen off or another app in front.
 */
public final class WorkService extends Service {
    private static final String CHANNEL = "work";
    private static final int ID = 1;
    /** Asked for, and really in the foreground: stopping it in between crashes the app. */
    private static boolean running, shown;
    private static JSONObject work;
    private PowerManager.WakeLock awake;

    /** Main thread; null when there is nothing left to do. */
    static void update(Context context, JSONObject now) {
        work = now;
        Intent intent = new Intent(context, WorkService.class);
        if (now == null) {
            if (shown) context.stopService(intent);
        } else if (running) {
            context.getSystemService(NotificationManager.class).notify(ID, notification(context));
        } else {
            try {
                context.startForegroundService(intent);
                running = true;
            } catch (IllegalStateException e) {
                // Work that began with the app out of sight just goes on without it.
                Log.w("flagtune", "no foreground service: " + e.getMessage());
            }
        }
    }

    private static Notification notification(Context context) {
        String kind = work == null ? "" : work.optString("kind"), stage = work == null ? "" : work.optString("stage");
        int percent = work == null ? 0 : work.optInt("percent");
        boolean download = stage.equals("downloading");
        int title = download ? R.string.downloading : stage.equals("tuning") ? R.string.measuring
                : kind.equals("reply") ? R.string.answering : R.string.working;
        context.getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, context.getString(R.string.channel), NotificationManager.IMPORTANCE_LOW));
        Intent open = new Intent(context, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        Notification.Builder b = new Notification.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.ic_work)
                .setContentTitle(context.getString(title))
                .setContentIntent(PendingIntent.getActivity(context, 0, open, PendingIntent.FLAG_IMMUTABLE))
                .setOnlyAlertOnce(true)
                .setOngoing(true)
                .setProgress(100, percent, !download);
        if (download) b.setContentText(percent + "%");
        return b.build();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        try {
            startForeground(ID, notification(this), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
            shown = true;
        } catch (IllegalStateException e) {
            Log.w("flagtune", "today's background time is used up: " + e.getMessage());
            work = null;
        }
        if (work == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (awake == null) {
            awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "flagtune:work");
            awake.acquire(6 * 60 * 60 * 1000L);
        }
        return START_NOT_STICKY;
    }

    /** Android 15 gives this kind of service six hours a day. */
    @Override
    public void onTimeout(int startId, int type) {
        stopSelf();
    }

    @Override
    public void onDestroy() {
        running = shown = false;
        if (awake != null && awake.isHeld()) awake.release();
        awake = null;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
