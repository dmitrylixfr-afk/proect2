require('dotenv').config();
const express = require("express");
const multer = require("multer");
const fs = require("fs");
const cors = require("cors");

const app = express();
const upload = multer({ dest: "uploads/" });

app.use(cors());
app.use(express.json());
app.use(express.static(__dirname));

async function getAICaption(imageBuffer, token) {
    // Очистка токена от любых невидимых символов
    const cleanToken = token.trim().replace(/[^a-zA-Z0-9_]/g, "");
    const modelUrl = "https://api-inference.huggingface.co/models/microsoft/git-base-coco";
    
    while (true) {
        console.log(">>> [HuggingFace]: Запрос к Microsoft AI...");
        const response = await fetch(modelUrl, {
            headers: { 
                Authorization: `Bearer ${cleanToken}`,
                "Content-Type": "application/octet-stream"
            },
            method: "POST",
            body: imageBuffer,
        });

        const contentType = response.headers.get("content-type");
        
        // Если летит не JSON (обычно HTML ошибка 401/404/503)
        if (!contentType || !contentType.includes("application/json")) {
            console.log(">>> [HuggingFace]: Ошибка сервера (не JSON). Проверьте VPN или токен. Ждем 5 сек...");
            await new Promise(r => setTimeout(r, 5000));
            continue;
        }

        const data = await response.json();

        if (data.error && data.error.includes("loading")) {
            const wait = Math.round(data.estimated_time || 15);
            console.log(`>>> [HuggingFace]: Прогрев... ждем ${wait} сек.`);
            await new Promise(r => setTimeout(r, wait * 1000));
            continue;
        }

        if (!response.ok) throw new Error(data.error || "Ошибка API");
        return data[0].generated_text;
    }
}

app.post("/generate", upload.single("image"), async (req, res) => {
    try {
        if (!req.file) return res.status(400).send("Файл не выбран");
        console.log(">>> [Server]: Начало процесса...");

        // 1. Узнаем, что на фото
        const caption = await getAICaption(fs.readFileSync(req.file.path), process.env.HF_TOKEN);
        const prompt = caption.split(' ').pop().replace(/[^a-zA-Z]/g, "");
        console.log(`>>> [AI]: Объект распознан -> ${prompt}`);

        // 2. Делаем 3D в Tripo3D
        const tripoRes = await fetch("https://api.tripo3d.ai/v2/openapi/task", {
            method: "POST",
            headers: { 
                "Authorization": `Bearer ${process.env.TRIPO_KEY.trim()}`, 
                "Content-Type": "application/json" 
            },
            body: JSON.stringify({ 
                type: "text_to_model", 
                prompt: `3d model of ${prompt}, high quality`, 
                model_version: "v2.0-20240919" 
            })
        });

        const tripoData = await tripoRes.json();
        const taskId = tripoData.data.task_id;
        let modelUrl = "";

        // 3. Ждем готовности
        for (let i = 0; i < 40; i++) {
            await new Promise(r => setTimeout(r, 4000));
            const check = await fetch(`https://api.tripo3d.ai/v2/openapi/task/${taskId}`, {
                headers: { "Authorization": `Bearer ${process.env.TRIPO_KEY.trim()}` }
            });
            const statusData = await check.json();
            console.log(">>> [Tripo3D]:", statusData.data?.status);
            if (statusData.data?.status === "SUCCEEDED") {
                modelUrl = statusData.data.output.model;
                break;
            }
        }

        res.json({ object: prompt, model: modelUrl });
    } catch (err) {
        console.error("Ошибка:", err.message);
        res.status(500).send(err.message);
    } finally {
        if (req.file) fs.unlinkSync(req.file.path);
    }
});

app.listen(3000, () => console.log("Сервер готов на http://localhost:3000"));