import { useState, useCallback } from 'react'

const API_BASE = '/api'

export function useRAG() {
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [health, setHealth] = useState(null)
  const [uploadedFiles, setUploadedFiles] = useState([])
  const [indexReady, setIndexReady] = useState(false)

  const ask = useCallback(async (question) => {
    const userMsg = { role: 'user', content: question, timestamp: Date.now() }
    setMessages(prev => [...prev, userMsg])
    setLoading(true)

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: 5, use_reranker: true }),
      })

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Request failed' }))
        throw new Error(err.detail || `HTTP ${res.status}`)
      }

      const data = await res.json()

      const assistantMsg = {
        role: 'assistant',
        content: data.answer,
        citations: data.citations || [],
        sources: data.sources || [],
        latency_ms: data.latency_ms,
        timestamp: Date.now(),
      }

      setMessages(prev => [...prev, assistantMsg])
      return data
    } catch (err) {
      const errorMsg = {
        role: 'assistant',
        content: `Sorry, something went wrong: ${err.message}`,
        error: true,
        timestamp: Date.now(),
      }
      setMessages(prev => [...prev, errorMsg])
      throw err
    } finally {
      setLoading(false)
    }
  }, [])

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/health`)
      const data = await res.json()
      setHealth(data)
      setIndexReady(data.index_loaded)
      return data
    } catch {
      setHealth({ status: 'unreachable', index_loaded: false, total_chunks: 0 })
      setIndexReady(false)
    }
  }, [])

  const fetchUploadedFiles = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/upload/list`)
      const data = await res.json()
      setUploadedFiles(data.documents || [])
      return data.documents
    } catch {
      setUploadedFiles([])
    }
  }, [])

  const handleUploadComplete = useCallback((stats) => {
    setIndexReady(true)
    fetchUploadedFiles()
    checkHealth()
  }, [fetchUploadedFiles, checkHealth])

  const handleClearUploads = useCallback(() => {
    setUploadedFiles([])
    setIndexReady(false)
    setMessages([])
    checkHealth()
  }, [checkHealth])

  const clearMessages = useCallback(() => setMessages([]), [])

  return {
    messages,
    loading,
    health,
    uploadedFiles,
    indexReady,
    ask,
    checkHealth,
    clearMessages,
    fetchUploadedFiles,
    handleUploadComplete,
    handleClearUploads,
  }
}