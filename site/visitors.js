// The three public pages share one Flag Counter. The globe uses only aggregate counts.
(() => {
  const footer = document.querySelector("footer");
  if (!footer || document.getElementById("visitor-map")) return;

  const report = new URL("https://s05.flagcounter.com/countries/m9N/");
  const counterId = report.pathname.split("/")[2];
  const snapshot = /* VISITOR_TOTALS */ null;
  const countries = snapshot?.countries || [];
  const figure = document.createElement("figure");
  figure.id = "visitor-map";
  figure.setAttribute("aria-label", "Visitor statistics");
  figure.innerHTML = `
    <figcaption>
      <strong>Visitor locations</strong>
      <div class="sources">
        <a href="${report.href}" rel="noreferrer">Live statistics</a> ·
        <a href="${report.origin}/privacy.html" rel="noreferrer">Privacy</a>
      </div>
    </figcaption>`;
  const sources = figure.querySelector(".sources");
  const list = document.createElement("ul");
  list.className = "locations";
  list.setAttribute("aria-label", "Visitors by country or region");
  if (countries.length) {
    const date = document.createElement("time");
    date.dateTime = snapshot.date;
    const format = { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" };
    date.textContent = "As of " + new Date(snapshot.date).toLocaleDateString("en-GB", format);
    sources.before(date, list);
  }
  footer.before(figure);

  function renderLocations(globe) {
    for (const country of countries) {
      const item = document.createElement("li");
      const point = globe?.locations[country.code];
      const row = document.createElement(point ? "button" : "span");
      if (point) {
        row.type = "button";
        row.title = "Show " + country.name + " on the globe";
        row.addEventListener("click", () => globe.focus(point));
      }
      const label = document.createElement("span");
      label.className = "place";
      label.textContent = country.name;
      const count = document.createElement("span");
      count.textContent = country.visitors.toLocaleString("en");
      row.append(label, count);
      item.append(row);
      list.append(item);
    }
  }

  // The live mini counter stays visible and links to the provider's full report.
  function loadCounter() {
    const link = document.createElement("a");
    link.className = "live-count";
    link.href = new URL("/more/" + counterId, report).href;
    link.rel = "noreferrer";
    const image = new Image(160, 20);
    image.alt = "Live page views from Flag Counter";
    image.referrerPolicy = "no-referrer";
    image.fetchPriority = "low";
    image.addEventListener("error", () => link.remove(), { once: true });
    link.append(image);
    sources.before(link);
    image.src = report.origin + "/mini/" + counterId +
      "/bg_FFFFFF/txt_224B8D/border_FFFFFF/flags_0/";
  }

  if (location.origin === "https://jiachenlei.github.io" &&
      !navigator.globalPrivacyControl && navigator.doNotTrack !== "1") {
    if (document.prerendering) {
      document.addEventListener("prerenderingchange", loadCounter, { once: true });
    } else {
      loadCounter();
    }
  }

  async function showGlobe() {
    const response = await fetch("assets/visitor-globe.json");
    if (!response.ok) throw new Error("Globe data unavailable");
    const { land, locations } = await response.json();
    const atlas = document.createElement("div");
    atlas.className = "atlas";
    atlas.innerHTML = `
      <button type="button" aria-label="Rotate globe west">‹</button>
      <canvas width="540" height="540" tabindex="0" role="img"
        aria-label="Visitor locations by country or region. Drag or use the arrow keys to rotate."></canvas>
      <button type="button" aria-label="Rotate globe east">›</button>`;
    const canvas = atlas.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rad = Math.PI / 180;
    const radius = 102;
    const markers = countries.map(c => locations[c.code]).filter(Boolean);
    const [initialLon, initialLat] = markers[0] || [100, 35];
    let longitude = initialLon - 14;
    let latitude = initialLat / 2;
    const dots = [];
    for (const [lat, longitudes] of land) {
      const parallel = Math.cos(lat * rad);
      const y = Math.sin(lat * rad);
      for (const lon of longitudes) {
        dots.push([parallel * Math.sin(lon * rad), y, parallel * Math.cos(lon * rad)]);
      }
    }

    ctx.setTransform(2.5, 0, 0, 2.5, 270, 270);
    const sea = ctx.createRadialGradient(-34, -44, 8, -18, -18, 133);
    sea.addColorStop(0, "#ffffff");
    sea.addColorStop(.72, "#ecf4fa");
    sea.addColorStop(1, "#c1d6e7");
    const ink = ctx.createLinearGradient(-65, -80, 62, 92);
    ink.addColorStop(0, "#76a8c2");
    ink.addColorStop(.58, "#416f9a");
    ink.addColorStop(1, "#183f70");

    function circle(x, y, size, color) {
      ctx.beginPath();
      ctx.arc(x, y, size, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }

    function draw() {
      ctx.clearRect(-108, -108, 216, 216);
      circle(0, 0, radius, sea);
      ctx.strokeStyle = "#c2d6e6";
      ctx.lineWidth = .7;
      ctx.stroke();

      // Rotate geographic coordinates into an orthographic view and cull the far side.
      const sinLon = Math.sin(longitude * rad);
      const cosLon = Math.cos(longitude * rad);
      const sinLat = Math.sin(latitude * rad);
      const cosLat = Math.cos(latitude * rad);
      function project(lon, lat) {
        const delta = (lon - longitude) * rad;
        const front = Math.cos(lat * rad) * Math.cos(delta);
        const up = Math.sin(lat * rad);
        if (front * cosLat + up * sinLat < 0) return null;
        return [
          radius * Math.cos(lat * rad) * Math.sin(delta),
          radius * (front * sinLat - up * cosLat)
        ];
      }

      ctx.beginPath();
      function gridLine(start, end, pointAt) {
        let connected = false;
        for (let degree = start; degree <= end; degree += 2) {
          const point = pointAt(degree);
          if (point) {
            if (connected) ctx.lineTo(...point);
            else ctx.moveTo(...point);
          }
          connected = Boolean(point);
        }
      }
      for (let angle = -180; angle < 180; angle += 30) {
        gridLine(-90, 90, lat => project(angle, lat));
      }
      for (let angle = -60; angle <= 60; angle += 30) {
        gridLine(-180, 180, lon => project(lon, angle));
      }
      ctx.strokeStyle = "rgba(77,122,164,.19)";
      ctx.lineWidth = .5;
      ctx.stroke();

      ctx.beginPath();
      for (const [east, up, north] of dots) {
        const front = north * cosLon + east * sinLon;
        const depth = front * cosLat + up * sinLat;
        if (depth <= 0) continue;
        const x = radius * (east * cosLon - north * sinLon);
        const y = radius * (front * sinLat - up * cosLat);
        const size = .42 + .68 * Math.sqrt(depth);
        ctx.moveTo(x + size, y);
        ctx.arc(x, y, size, 0, Math.PI * 2);
      }
      ctx.fillStyle = ink;
      ctx.fill();
      for (const location of markers) {
        const point = project(...location);
        if (!point) continue;
        circle(...point, 8.5, "rgba(224,95,39,.2)");
        circle(...point, 5.1, "#fff");
        circle(...point, 3.6, "#e46a34");
      }
    }

    function rotate(deltaLon, deltaLat = 0) {
      longitude += deltaLon;
      latitude = Math.max(-85, Math.min(85, latitude + deltaLat));
      draw();
    }
    const [west, east] = atlas.querySelectorAll("button");
    west.addEventListener("click", () => rotate(-35));
    east.addEventListener("click", () => rotate(35));
    canvas.addEventListener("keydown", event => {
      const step = { ArrowLeft: [-20], ArrowRight: [20], ArrowUp: [0, 15], ArrowDown: [0, -15] };
      if (!step[event.key]) return;
      event.preventDefault();
      rotate(...step[event.key]);
    });
    let last;
    canvas.addEventListener("pointerdown", event => {
      canvas.setPointerCapture(event.pointerId);
      last = event;
    });
    canvas.addEventListener("pointermove", event => {
      if (!last || !canvas.hasPointerCapture(event.pointerId)) return;
      const scale = 120 / canvas.clientWidth;
      rotate((last.clientX - event.clientX) * scale, (event.clientY - last.clientY) * scale);
      last = event;
    });
    canvas.addEventListener("lostpointercapture", () => { last = null; });
    draw();
    figure.prepend(atlas);
    return {
      locations,
      focus([lon, lat]) {
        longitude = lon;
        latitude = lat;
        draw();
      }
    };
  }

  showGlobe().then(renderLocations, () => renderLocations());
})();
