import React from 'react';
import { Check, Trash2 } from 'lucide-react';

const TodoItem = ({ todo, onToggle, onDelete }) => {
  return (
    <div className={`todo-item ${todo.completed ? 'completed' : ''}`}>
      <div className="todo-item-content" onClick={() => onToggle(todo._id, todo.completed)}>
        <div className={`checkbox-container ${todo.completed ? 'completed' : ''}`}>
          {todo.completed && <Check size={16} strokeWidth={3} />}
        </div>
        <span className={`todo-text ${todo.completed ? 'completed' : ''}`}>
          {todo.text}
        </span>
      </div>
      <button 
        className="delete-btn" 
        onClick={() => onDelete(todo._id)}
        aria-label="Delete todo"
      >
        <Trash2 size={20} />
      </button>
    </div>
  );
};

export default TodoItem;
