// src/App.jsx
import React from 'react';
import Query from './components/Query';
import Upload from './components/Upload';
import './App.css'; // <-- Import our stylesheet

function App() {
  return (
    <div className="container">
      <header className="header">
        <h1>Orion RAG System</h1>
        <p>The self-optimizing, multi-agent AI knowledge base.</p>
      </header>

      <main className="main-grid">
        <Query />
        <Upload />
      </main>
    </div>
  );
}
export default App;