import React from 'react';
import TodoItem from './TodoItem';
import { ListTodo } from 'lucide-react';

const TodoList = ({ todos, onToggle, onDelete, loading }) => {
  if (loading) {
    return <div className="loading">Loading your tasks...</div>;
  }

  if (todos.length === 0) {
    return (
      <div className="empty-state">
        <ListTodo className="empty-state-icon" />
        <p>No tasks yet. Add one above to get started!</p>
      </div>
    );
  }

  return (
    <div className="todo-list">
      {todos.map((todo) => (
        <TodoItem 
          key={todo._id} 
          todo={todo} 
          onToggle={onToggle} 
          onDelete={onDelete} 
        />
      ))}
    </div>
  );
};

export default TodoList;
