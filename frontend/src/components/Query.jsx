// src/components/Query.jsx
import React, { useState } from 'react';

export default function Query() {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (isLoading || !query.trim()) return;
    setIsLoading(true);
    setResponse('');
    const eventSource = new EventSource(`http://localhost:8000/query/?query=${encodeURIComponent(query)}`);

    eventSource.onmessage = (event) => {
      setResponse(prevResponse => prevResponse + event.data);
    };

    eventSource.onerror = (err) => {
      console.error("EventSource connection closed or error:", err);
      eventSource.close();
      setIsLoading(false); // Ensure loading stops on error or completion
    };
  };

  return (
    <div className="card">
      <h2>Query the Knowledge Base</h2>
      <div className="response-area">
        <p>{response || "Your answer will appear here..."}</p>
        {isLoading && !response && <p>Thinking...</p>}
      </div>
      <form onSubmit={handleSubmit}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className="form-input"
          placeholder="Ask a question..."
          disabled={isLoading}
        />
        <button
          type="submit"
          className="btn btn-blue"
          disabled={isLoading}
        >
          {isLoading ? 'Processing...' : 'Send Query'}
        </button>
      </form>
    </div>
  );
}