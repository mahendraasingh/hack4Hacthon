import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Plus } from 'lucide-react';
import TodoList from './components/TodoList';

const API_BASE_URL = 'http://localhost:5000/api/todos';

function App() {
  const [todos, setTodos] = useState([]);
  const [newTodoText, setNewTodoText] = useState('');
  const [loading, setLoading] = useState(true);

  // Fetch todos on mount
  useEffect(() => {
    fetchTodos();
  }, []);

  const fetchTodos = async () => {
    try {
      setLoading(true);
      const response = await axios.get(API_BASE_URL);
      setTodos(response.data);
    } catch (error) {
      console.error('Error fetching todos:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleAddTodo = async (e) => {
    e.preventDefault();
    if (!newTodoText.trim()) return;

    try {
      const response = await axios.post(API_BASE_URL, {
        text: newTodoText.trim(),
      });
      // Add the new todo to the beginning of the list
      setTodos([response.data, ...todos]);
      setNewTodoText('');
    } catch (error) {
      console.error('Error adding todo:', error);
    }
  };

  const handleToggleTodo = async (id, currentStatus) => {
    try {
      // Optimistic UI update
      setTodos(todos.map(todo => 
        todo._id === id ? { ...todo, completed: !currentStatus } : todo
      ));

      const response = await axios.put(`${API_BASE_URL}/${id}`, {
        completed: !currentStatus,
      });
      
      // Sync with server response
      setTodos(todos.map(todo => 
        todo._id === id ? response.data : todo
      ));
    } catch (error) {
      console.error('Error updating todo:', error);
      // Revert on error
      fetchTodos();
    }
  };

  const handleDeleteTodo = async (id) => {
    try {
      // Optimistic UI update
      setTodos(todos.filter(todo => todo._id !== id));

      await axios.delete(`${API_BASE_URL}/${id}`);
    } catch (error) {
      console.error('Error deleting todo:', error);
      // Revert on error
      fetchTodos();
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1 className="app-title">Task Master</h1>
        <p className="app-subtitle">Elevate your productivity</p>
      </header>

      <main>
        <form className="todo-form" onSubmit={handleAddTodo}>
          <input
            type="text"
            className="todo-input"
            placeholder="What needs to be done?"
            value={newTodoText}
            onChange={(e) => setNewTodoText(e.target.value)}
          />
          <button type="submit" className="add-btn" aria-label="Add task">
            <Plus size={24} strokeWidth={3} />
          </button>
        </form>

        <TodoList 
          todos={todos} 
          loading={loading}
          onToggle={handleToggleTodo} 
          onDelete={handleDeleteTodo} 
        />
      </main>
    </div>
  );
}

export default App;
