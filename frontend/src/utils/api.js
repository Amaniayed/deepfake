import axios from 'axios'

const api = axios.create({ baseURL: '/api', timeout: 60000 })

export async function analyzeAudio(file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await api.post('/detect', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return response.data
}

export async function generateDeepfake({ text, language = 'fr', speed = 1.0 }) {
  const response = await api.post('/generate', { text, language, speed })
  return response.data
}

export async function getHistory(limit = 20, offset = 0) {
  const response = await api.get('/history', { params: { limit, offset } })
  return response.data
}

export async function getStats() {
  const response = await api.get('/stats')
  return response.data
}
