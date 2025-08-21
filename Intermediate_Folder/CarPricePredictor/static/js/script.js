// Always clear the username and password fields on page load
window.addEventListener('DOMContentLoaded', () => {
    const u = document.getElementById('username');
    const p = document.getElementById('password');
    if (u) u.value = '';
    if (p) p.value = '';
});

// Optional: countUpPrice animation if this page ever shows predicted price
document.addEventListener("DOMContentLoaded", () => {
    const el = document.getElementById("countUpPrice");
    if (el) {
        const priceStr = el.dataset.price;
        const targetPrice = parseFloat(priceStr);
        if (!isNaN(targetPrice)) {
            const duration = 1500;
            const fps = 60;
            const totalFrames = Math.round(duration / (1000 / fps));
            let frame = 0;
            const counter = setInterval(() => {
                frame++;
                const progress = frame / totalFrames;
                const currentValue = (targetPrice * progress).toFixed(2);
                el.textContent = currentValue;
                if (frame === totalFrames) clearInterval(counter);
            }, 1000 / fps);
        }
    }
});
