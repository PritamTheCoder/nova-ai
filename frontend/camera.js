// Consented camera preview. Frames leave the browser only when NOVA's look_at_camera tool asks.
// The first frames can take a moment after play(); wait this long for one before giving up.
const FIRST_FRAME_WAIT_MS = 2000;

function waitForPicture(video, timeoutMs) {
  if (video.videoWidth) return Promise.resolve(true);
  return new Promise((resolve) => {
    const done = (ok) => {
      clearTimeout(timer);
      video.removeEventListener("loadeddata", onData);
      resolve(ok);
    };
    const onData = () => done(Boolean(video.videoWidth));
    const timer = setTimeout(() => done(Boolean(video.videoWidth)), timeoutMs);
    video.addEventListener("loadeddata", onData);
  });
}

// onEnded runs if the camera stops by itself (unplugged, or taken by another app).
export async function startCamera(video, onEnded = () => {}) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    audio: false,
  });
  const [track] = stream.getVideoTracks();
  track?.addEventListener("ended", onEnded);
  video.srcObject = stream;
  await video.play();
  const canvas = document.createElement("canvas");

  return {
    async captureJpeg(maxWidth = 640, quality = 0.7) {
      if (track?.readyState !== "live") return null;
      if (!(await waitForPicture(video, FIRST_FRAME_WAIT_MS))) return null;
      const scale = Math.min(1, maxWidth / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL("image/jpeg", quality);
      return dataUrl.slice(dataUrl.indexOf(",") + 1);
    },
    stop() {
      track?.removeEventListener("ended", onEnded);
      stream.getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    },
  };
}
