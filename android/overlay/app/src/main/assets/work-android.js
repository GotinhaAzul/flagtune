// Android Work uses the system folder picker and exports copies.
// The desktop File System Access API is not needed inside the WebView.
(() => {
  const native = window.FlagtuneNative;
  if (!native) return;
  let picker, saver, imagePicker;
  const deliver = (resolve, reject, data) => {
    if (data?.error) reject(new Error(data.error));
    else resolve(data || null);
  };
  function requestFolder(open) {
      if (picker) return Promise.reject(new Error('A folder picker is already open.'));
      return new Promise((resolve, reject) => {
        picker = data => { picker = null; deliver(resolve, reject, data); };
        try { open(); }
        catch (e) { picker = null; reject(e); }
      });
  }
  window.FlagtuneWork = Object.freeze({
    choose() { return requestFolder(() => native.chooseWorkFolder()); },
    restore() { return typeof native.restoreWorkFolder === 'function'
      ? requestFolder(() => native.restoreWorkFolder()) : Promise.resolve(null); },
    picked(data) { picker?.(data); },
    pickImage() {
      if (imagePicker) return Promise.reject(new Error('An image picker is already open.'));
      return new Promise((resolve, reject) => {
        imagePicker = data => { imagePicker = null; deliver(resolve, reject, data); };
        try { native.chooseWorkImage(); }
        catch (e) { imagePicker = null; reject(e); }
      }).then(image => image ? window.FlagtuneWork.read(image.id, image.name, image.mime) : null);
    },
    imagePicked(data) { imagePicker?.(data); },
    async read(id, name, mime) {
      if (!/^[a-f0-9-]{36}$/.test(id)) throw new Error('Invalid document.');
      const res = await fetch('/work-file/' + id);
      if (!res.ok) throw new Error('Could not read this file. Choose its folder again.');
      return new File([await res.blob()], name, { type: mime || "" });
    },
    async exportCopy(bytes, name, mime) {
      if (saver) throw new Error('A save is already open.');
      const token = native.beginWorkExport(bytes.byteLength);
      if (!token) throw new Error('The file is too big to export or another save is open.');
      try {
        for (let i = 0; i < bytes.length; i += 48 * 1024) {
          const data = bytes.subarray(i, i + 48 * 1024);
          if (!native.appendWorkExport(token, btoa(String.fromCharCode(...data)))) {
            throw new Error('Could not prepare the edited file.');
          }
          if (i % (768 * 1024) === 0) await new Promise(resolve => setTimeout(resolve, 0));
        }
        return await new Promise((resolve, reject) => {
          saver = data => { saver = null; deliver(resolve, reject, data); };
          native.finishWorkExport(token, name, mime);
        });
      } finally { native.cancelWorkExport(token); }
    },
    saved(data) { saver?.(data); },
  });
})();
