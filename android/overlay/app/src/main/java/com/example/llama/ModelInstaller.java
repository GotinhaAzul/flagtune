package com.example.llama;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

final class ModelInstaller {
    private static final int BUFFER_SIZE = 256 * 1024;

    interface Progress {
        void update(long bytes, boolean verifying);
    }

    static File install(URL source, File target, long size, String sha256,
                        Runnable checkCancelled, Progress progress) throws IOException {
        File part = new File(target.getPath() + ".part");
        if (target.isFile() && target.length() == size) return target;
        if (target.exists() && !target.delete()) throw new IOException("Não consegui substituir o arquivo.");
        if (part.length() > size && !part.delete()) throw new IOException("Não consegui limpar o download.");
        long remaining = size - part.length();
        if (target.getParentFile().getUsableSpace() < remaining + 64L * 1024 * 1024) {
            throw new IOException("Libere espaço e tente novamente.");
        }
        if (remaining > 0) download(source, part, size, checkCancelled, progress);
        checkCancelled.run();
        progress.update(size, true);
        if (part.length() != size || !sha256.equals(hash(part, checkCancelled))) {
            part.delete();
            throw new IOException("O download não passou na verificação. Tente novamente.");
        }
        checkCancelled.run();
        if (!part.renameTo(target)) throw new IOException("Não consegui salvar o modelo.");
        return target;
    }

    private static void download(URL source, File part, long size,
                                 Runnable checkCancelled, Progress progress) throws IOException {
        long offset = part.length();
        HttpURLConnection http = (HttpURLConnection) source.openConnection();
        http.setConnectTimeout(20_000);
        http.setReadTimeout(20_000);
        http.setRequestProperty("Accept-Encoding", "identity");
        if (offset > 0) http.setRequestProperty("Range", "bytes=" + offset + "-");
        try {
            int code = http.getResponseCode();
            if (code == HttpURLConnection.HTTP_PARTIAL) {
                String expected = "bytes " + offset + "-" + (size - 1) + "/" + size;
                if (!expected.equals(http.getHeaderField("Content-Range"))) {
                    throw new IOException("O servidor enviou um trecho inesperado. Tente novamente.");
                }
            } else if (code == HttpURLConnection.HTTP_OK) {
                if (offset > 0
                        && part.getParentFile().getUsableSpace() + offset < size + 64L * 1024 * 1024) {
                    throw new IOException("Libere espaço e tente novamente.");
                }
                offset = 0;
            } else {
                throw new IOException("Download temporariamente indisponível (HTTP " + code + ").");
            }
            long length = http.getContentLengthLong();
            if (length >= 0 && length != size - offset) throw new IOException("Tamanho inesperado do download.");
            try (InputStream in = http.getInputStream(); FileOutputStream out = new FileOutputStream(part, offset > 0)) {
                byte[] buffer = new byte[BUFFER_SIZE];
                long count = offset;
                progress.update(count, false);
                long lastUpdate = count;
                while (true) {
                    checkCancelled.run();
                    int n = in.read(buffer);
                    if (n < 0) break;
                    if (count + n > size) throw new IOException("Download maior que o esperado.");
                    out.write(buffer, 0, n);
                    count += n;
                    if (count - lastUpdate >= 2L * 1024 * 1024 || count == size) {
                        progress.update(count, false);
                        lastUpdate = count;
                    }
                }
                if (count != size) throw new IOException("Download interrompido. Pode continuar de onde parou.");
            }
        } finally {
            http.disconnect();
        }
    }

    private static String hash(File file, Runnable checkCancelled) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = new FileInputStream(file)) {
                byte[] buffer = new byte[BUFFER_SIZE];
                for (int n; (n = in.read(buffer)) != -1;) {
                    checkCancelled.run();
                    digest.update(buffer, 0, n);
                }
            }
            StringBuilder hex = new StringBuilder(64);
            for (byte b : digest.digest()) {
                hex.append(Character.forDigit((b & 0xff) >>> 4, 16));
                hex.append(Character.forDigit(b & 0xf, 16));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }
}
